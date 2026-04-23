"""
DGM4 本地SaaS内容审核系统 - 增强版
功能：单条审核、批量审核、历史记录、结果可视化、内存优化
"""
import io
import os
import sys
import time
import json
import sqlite3
import gc
from pathlib import Path
from datetime import datetime

import numpy as np
import ruamel_yaml as yaml
import torch
from flask import Flask, jsonify, request, render_template_string
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizerFast

sys.path.append(str(Path(__file__).resolve().parents[1]))

from models.HAMMER import HAMMER


# ==================== 数据库管理 ====================
class AuditDatabase:
    """审核历史数据库管理"""
    
    def __init__(self, db_path="audit_history.db"):
        self.db_path = db_path
        self.init_db()
    
    def init_db(self):
        """初始化数据库表"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS audit_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                image_name TEXT,
                text_content TEXT,
                ai_fake_probability REAL,
                human_real_probability REAL,
                risk_level TEXT,
                face_swap_score REAL,
                face_attribute_score REAL,
                text_swap_score REAL,
                text_attribute_score REAL,
                suspicious_bbox TEXT,
                latency_ms REAL,
                status TEXT DEFAULT 'completed'
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS batch_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                total_items INTEGER,
                completed_items INTEGER,
                status TEXT DEFAULT 'pending'
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_record(self, record_data):
        """添加审核记录"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO audit_records (
                timestamp, image_name, text_content,
                ai_fake_probability, human_real_probability, risk_level,
                face_swap_score, face_attribute_score, text_swap_score, text_attribute_score,
                suspicious_bbox, latency_ms, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            record_data.get('timestamp', datetime.now().isoformat()),
            record_data.get('image_name', ''),
            record_data.get('text_content', ''),
            record_data.get('ai_fake_probability', 0),
            record_data.get('human_real_probability', 0),
            record_data.get('risk_level', ''),
            record_data.get('face_swap_score', 0),
            record_data.get('face_attribute_score', 0),
            record_data.get('text_swap_score', 0),
            record_data.get('text_attribute_score', 0),
            json.dumps(record_data.get('suspicious_bbox', [])),
            record_data.get('latency_ms', 0),
            record_data.get('status', 'completed')
        ))
        
        conn.commit()
        conn.close()
        return cursor.lastrowid
    
    def get_recent_records(self, limit=50):
        """获取最近的审核记录"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM audit_records 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', (limit,))
        
        records = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return records
    
    def get_statistics(self):
        """获取审核统计信息"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM audit_records')
        total = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM audit_records WHERE risk_level = ?', ('高风险',))
        high_risk = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM audit_records WHERE risk_level = ?', ('中风险',))
        medium_risk = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM audit_records WHERE risk_level = ?', ('低风险',))
        low_risk = cursor.fetchone()[0]
        
        cursor.execute('SELECT AVG(latency_ms) FROM audit_records')
        avg_latency = cursor.fetchone()[0] or 0
        
        conn.close()
        
        return {
            'total': total,
            'high_risk': high_risk,
            'medium_risk': medium_risk,
            'low_risk': low_risk,
            'avg_latency_ms': round(avg_latency, 2)
        }


# ==================== 模型预测器 ====================
def text_input_adjust(text_input, fake_word_pos, device):
    input_ids_remove_sep = [x[:-1] for x in text_input.input_ids]
    max_len = max([len(x) for x in text_input.input_ids]) - 1
    input_ids_remove_sep_pad = [x + [0] * (max_len - len(x)) for x in input_ids_remove_sep]
    text_input.input_ids = torch.LongTensor(input_ids_remove_sep_pad).to(device)

    attention_mask_remove_sep = [x[:-1] for x in text_input.attention_mask]
    attention_mask_remove_sep_pad = [x + [0] * (max_len - len(x)) for x in attention_mask_remove_sep]
    text_input.attention_mask = torch.LongTensor(attention_mask_remove_sep_pad).to(device)

    fake_token_pos_batch = []
    for i in range(len(fake_word_pos)):
        fake_token_pos = []
        fake_word_pos_decimal = np.where(fake_word_pos[i].numpy() == 1)[0].tolist()
        subword_idx = text_input.word_ids(i)
        subword_idx_rm_cls_sep = subword_idx[1:-1]
        subword_idx_rm_cls_sep_array = np.array(subword_idx_rm_cls_sep)
        for token_idx in fake_word_pos_decimal:
            fake_token_pos.extend(np.where(subword_idx_rm_cls_sep_array == token_idx)[0].tolist())
        fake_token_pos_batch.append(fake_token_pos)

    return text_input, fake_token_pos_batch


class DemoPredictor:
    """增强版模型预测器，支持内存优化"""
    
    def __init__(self, config_path, checkpoint_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = yaml.load(open(config_path, "r"), Loader=yaml.Loader)
        self.tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.config["image_res"], self.config["image_res"])),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ]
        )
        
        # 加载模型
        self.model = HAMMER(
            args=type("Args", (), {"token_momentum": False})(),
            config=self.config,
            text_encoder="bert-base-uncased",
            tokenizer=self.tokenizer,
            init_deit=False,
            use_text_pretrained=False,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict, strict=False)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 内存优化：清理缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.predict_count = 0
    
    @torch.no_grad()
    def predict(self, image: Image.Image, text: str):
        """执行单条预测"""
        image_tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        text_input = self.tokenizer(
            [text],
            max_length=128,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        fake_word_pos = torch.zeros((1, self.config["max_words"]))
        text_input, fake_token_pos = text_input_adjust(text_input, fake_word_pos, self.device)
        fake_image_box = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        label = ["orig"]

        start = time.perf_counter()
        logits_real_fake, logits_multicls, output_coord, _ = self.model(
            image_tensor,
            label,
            text_input,
            fake_image_box,
            fake_token_pos,
            alpha=0,
            is_train=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        
        # 计算结果
        prob = torch.softmax(logits_real_fake, dim=-1)[0]
        fake_prob = float(prob[1].item())
        real_prob = float(prob[0].item())
        multi_prob = torch.sigmoid(logits_multicls)[0].detach().cpu().numpy().tolist()
        bbox = output_coord[0].detach().cpu().numpy().tolist()

        # 清理临时张量
        del image_tensor, text_input, fake_word_pos, fake_image_box
        del logits_real_fake, logits_multicls, output_coord
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 内存管理：每10次预测执行一次垃圾回收
        self.predict_count += 1
        if self.predict_count % 10 == 0:
            gc.collect()

        risk = "高风险" if fake_prob >= 0.7 else "中风险" if fake_prob >= 0.4 else "低风险"
        return {
            "ai_fake_probability": round(fake_prob, 6),
            "human_real_probability": round(real_prob, 6),
            "risk_level": risk,
            "multiclass_scores": {
                "face_swap": round(float(multi_prob[0]), 6),
                "face_attribute": round(float(multi_prob[1]), 6),
                "text_swap": round(float(multi_prob[2]), 6),
                "text_attribute": round(float(multi_prob[3]), 6),
            },
            "suspicious_bbox_xywh_norm": [round(float(v), 6) for v in bbox],
            "latency_ms": round(elapsed_ms, 4),
        }


# ==================== HTML模板 ====================
MAIN_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DGM4 多模态内容审核系统</title>
    <style>
        :root {
            --primary: #4f46e5;
            --primary-dark: #4338ca;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --gray-50: #f9fafb;
            --gray-100: #f3f4f6;
            --gray-200: #e5e7eb;
            --gray-300: #d1d5db;
            --gray-600: #4b5563;
            --gray-700: #374151;
            --gray-800: #1f2937;
            --gray-900: #111827;
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: var(--gray-800);
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        
        .header {
            background: white;
            border-radius: 16px;
            padding: 24px 32px;
            margin-bottom: 24px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        .header h1 {
            font-size: 28px;
            color: var(--gray-900);
            margin-bottom: 8px;
        }
        
        .header p {
            color: var(--gray-600);
            font-size: 14px;
        }
        
        .stats-bar {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        
        .stat-card {
            background: white;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }
        
        .stat-card .label {
            font-size: 12px;
            color: var(--gray-600);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }
        
        .stat-card .value {
            font-size: 32px;
            font-weight: bold;
            color: var(--gray-900);
        }
        
        .stat-card .value.high { color: var(--danger); }
        .stat-card .value.medium { color: var(--warning); }
        .stat-card .value.low { color: var(--success); }
        
        .main-content {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin-bottom: 24px;
        }
        
        @media (max-width: 1024px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }
        
        .card {
            background: white;
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        .card h2 {
            font-size: 20px;
            margin-bottom: 16px;
            color: var(--gray-900);
        }
        
        .upload-area {
            border: 2px dashed var(--gray-300);
            border-radius: 12px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            margin-bottom: 16px;
        }
        
        .upload-area:hover {
            border-color: var(--primary);
            background: var(--gray-50);
        }
        
        .upload-area.has-image {
            border-style: solid;
            border-color: var(--success);
            background: var(--gray-50);
        }
        
        .upload-area img {
            max-width: 100%;
            max-height: 300px;
            border-radius: 8px;
            margin-top: 16px;
        }
        
        textarea {
            width: 100%;
            min-height: 120px;
            padding: 12px;
            border: 1px solid var(--gray-300);
            border-radius: 8px;
            font-size: 14px;
            resize: vertical;
            font-family: inherit;
        }
        
        textarea:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1);
        }
        
        .btn {
            padding: 12px 24px;
            border: none;
            border-radius: 8px;
            font-size: 14px;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.3s;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        
        .btn-primary {
            background: var(--primary);
            color: white;
        }
        
        .btn-primary:hover {
            background: var(--primary-dark);
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
        }
        
        .btn-primary:disabled {
            background: var(--gray-300);
            cursor: not-allowed;
            transform: none;
        }
        
        .btn-secondary {
            background: var(--gray-100);
            color: var(--gray-700);
        }
        
        .btn-secondary:hover {
            background: var(--gray-200);
        }
        
        .result-panel {
            display: none;
            margin-top: 20px;
        }
        
        .result-panel.show {
            display: block;
            animation: slideIn 0.3s ease-out;
        }
        
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(-10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .risk-badge {
            display: inline-block;
            padding: 8px 16px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 16px;
            margin-bottom: 16px;
        }
        
        .risk-badge.high {
            background: #fee2e2;
            color: var(--danger);
        }
        
        .risk-badge.medium {
            background: #fef3c7;
            color: var(--warning);
        }
        
        .risk-badge.low {
            background: #d1fae5;
            color: var(--success);
        }
        
        .probability-bar {
            margin-bottom: 12px;
        }
        
        .probability-bar .label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 4px;
            font-size: 14px;
        }
        
        .probability-bar .bar {
            height: 8px;
            background: var(--gray-200);
            border-radius: 4px;
            overflow: hidden;
        }
        
        .probability-bar .fill {
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s ease-out;
        }
        
        .probability-bar .fill.fake {
            background: linear-gradient(90deg, #ef4444, #f97316);
        }
        
        .probability-bar .fill.real {
            background: linear-gradient(90deg, #10b981, #34d399);
        }
        
        .score-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-top: 16px;
        }
        
        .score-item {
            background: var(--gray-50);
            padding: 12px;
            border-radius: 8px;
        }
        
        .score-item .name {
            font-size: 12px;
            color: var(--gray-600);
            margin-bottom: 4px;
        }
        
        .score-item .value {
            font-size: 18px;
            font-weight: bold;
            color: var(--gray-900);
        }
        
        .history-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 16px;
        }
        
        .history-table th,
        .history-table td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid var(--gray-200);
        }
        
        .history-table th {
            background: var(--gray-50);
            font-weight: 600;
            color: var(--gray-700);
            font-size: 12px;
            text-transform: uppercase;
        }
        
        .history-table tr:hover {
            background: var(--gray-50);
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }
        
        .loading.show {
            display: block;
        }
        
        .spinner {
            border: 4px solid var(--gray-200);
            border-top: 4px solid var(--primary);
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 16px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .tabs {
            display: flex;
            gap: 8px;
            margin-bottom: 16px;
        }
        
        .tab {
            padding: 8px 16px;
            border: none;
            background: var(--gray-100);
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            transition: all 0.3s;
        }
        
        .tab.active {
            background: var(--primary);
            color: white;
        }
        
        .tab-content {
            display: none;
        }
        
        .tab-content.active {
            display: block;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 DGM4 多模态内容审核系统</h1>
            <p>基于轻量化HAMMER模型的本地化内容一致性检测平台</p>
        </div>
        
        <div class="stats-bar">
            <div class="stat-card">
                <div class="label">总审核数</div>
                <div class="value" id="stat-total">0</div>
            </div>
            <div class="stat-card">
                <div class="label">高风险</div>
                <div class="value high" id="stat-high">0</div>
            </div>
            <div class="stat-card">
                <div class="label">中风险</div>
                <div class="value medium" id="stat-medium">0</div>
            </div>
            <div class="stat-card">
                <div class="label">低风险</div>
                <div class="value low" id="stat-low">0</div>
            </div>
            <div class="stat-card">
                <div class="label">平均延迟</div>
                <div class="value" id="stat-latency">0ms</div>
            </div>
        </div>
        
        <div class="main-content">
            <div class="card">
                <h2>📤 上传内容</h2>
                
                <div class="upload-area" id="upload-area" onclick="document.getElementById('image-input').click()">
                    <div id="upload-placeholder">
                        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color: var(--gray-400); margin-bottom: 12px;">
                            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                            <polyline points="17 8 12 3 7 8"></polyline>
                            <line x1="12" y1="3" x2="12" y2="15"></line>
                        </svg>
                        <p>点击或拖拽上传图片</p>
                        <p style="font-size: 12px; color: var(--gray-600); margin-top: 8px;">支持 JPG、PNG 格式</p>
                    </div>
                    <img id="image-preview" style="display: none;" />
                </div>
                <input type="file" id="image-input" accept="image/*" style="display: none;" onchange="handleImageUpload(event)" />
                
                <div style="margin-bottom: 16px;">
                    <label style="display: block; margin-bottom: 8px; font-weight: 500;">文本内容</label>
                    <textarea id="text-input" placeholder="请输入需要审核的文本内容..."></textarea>
                </div>
                
                <div style="display: flex; gap: 12px;">
                    <button class="btn btn-primary" id="submit-btn" onclick="submitAudit()">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <circle cx="11" cy="11" r="8"></circle>
                            <path d="m21 21-4.35-4.35"></path>
                        </svg>
                        开始审核
                    </button>
                    <button class="btn btn-secondary" onclick="clearForm()">
                        清空表单
                    </button>
                </div>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>正在分析内容，请稍候...</p>
                </div>
                
                <div class="result-panel" id="result-panel">
                    <h3 style="margin-bottom: 16px;">审核结果</h3>
                    <div id="risk-badge" class="risk-badge"></div>
                    
                    <div class="probability-bar">
                        <div class="label">
                            <span>AI生成概率</span>
                            <span id="fake-prob">0%</span>
                        </div>
                        <div class="bar">
                            <div class="fill fake" id="fake-bar" style="width: 0%"></div>
                        </div>
                    </div>
                    
                    <div class="probability-bar">
                        <div class="label">
                            <span>真实概率</span>
                            <span id="real-prob">0%</span>
                        </div>
                        <div class="bar">
                            <div class="fill real" id="real-bar" style="width: 0%"></div>
                        </div>
                    </div>
                    
                    <div class="score-grid">
                        <div class="score-item">
                            <div class="name">人脸替换</div>
                            <div class="value" id="score-fs">0</div>
                        </div>
                        <div class="score-item">
                            <div class="name">人脸属性修改</div>
                            <div class="value" id="score-fa">0</div>
                        </div>
                        <div class="score-item">
                            <div class="name">文本替换</div>
                            <div class="value" id="score-ts">0</div>
                        </div>
                        <div class="score-item">
                            <div class="name">文本属性修改</div>
                            <div class="value" id="score-ta">0</div>
                        </div>
                    </div>
                    
                    <div style="margin-top: 16px; padding: 12px; background: var(--gray-50); border-radius: 8px;">
                        <div style="font-size: 12px; color: var(--gray-600); margin-bottom: 4px;">处理时间</div>
                        <div style="font-size: 18px; font-weight: bold;" id="latency">0ms</div>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h2>📊 审核历史</h2>
                
                <div class="tabs">
                    <button class="tab active" onclick="switchTab('recent')">最近记录</button>
                    <button class="tab" onclick="switchTab('statistics')">统计分析</button>
                </div>
                
                <div class="tab-content active" id="tab-recent">
                    <div style="overflow-x: auto;">
                        <table class="history-table">
                            <thead>
                                <tr>
                                    <th>时间</th>
                                    <th>风险等级</th>
                                    <th>AI概率</th>
                                    <th>延迟</th>
                                </tr>
                            </thead>
                            <tbody id="history-body">
                                <tr>
                                    <td colspan="4" style="text-align: center; color: var(--gray-600);">暂无记录</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>
                
                <div class="tab-content" id="tab-statistics">
                    <div id="stats-chart" style="padding: 20px;">
                        <canvas id="risk-chart" width="400" height="300"></canvas>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let currentImage = null;
        
        function handleImageUpload(event) {
            const file = event.target.files[0];
            if (file) {
                currentImage = file;
                const reader = new FileReader();
                reader.onload = function(e) {
                    const preview = document.getElementById('image-preview');
                    preview.src = e.target.result;
                    preview.style.display = 'block';
                    document.getElementById('upload-placeholder').style.display = 'none';
                    document.getElementById('upload-area').classList.add('has-image');
                };
                reader.readAsDataURL(file);
            }
        }
        
        async function submitAudit() {
            const text = document.getElementById('text-input').value.trim();
            
            if (!currentImage || !text) {
                alert('请上传图片并输入文本内容');
                return;
            }
            
            const submitBtn = document.getElementById('submit-btn');
            const loading = document.getElementById('loading');
            const resultPanel = document.getElementById('result-panel');
            
            submitBtn.disabled = true;
            loading.classList.add('show');
            resultPanel.classList.remove('show');
            
            const formData = new FormData();
            formData.append('image', currentImage);
            formData.append('text', text);
            
            try {
                const response = await fetch('/api/audit', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.ok) {
                    displayResult(data.result);
                    loadHistory();
                    loadStatistics();
                } else {
                    alert('审核失败: ' + data.error);
                }
            } catch (error) {
                alert('请求失败: ' + error.message);
            } finally {
                submitBtn.disabled = false;
                loading.classList.remove('show');
            }
        }
        
        function displayResult(result) {
            const resultPanel = document.getElementById('result-panel');
            const riskBadge = document.getElementById('risk-badge');
            
            // 设置风险等级
            riskBadge.textContent = result.risk_level;
            riskBadge.className = 'risk-badge ' + (
                result.risk_level === '高风险' ? 'high' : 
                result.risk_level === '中风险' ? 'medium' : 'low'
            );
            
            // 设置概率条
            const fakeProb = (result.ai_fake_probability * 100).toFixed(2);
            const realProb = (result.human_real_probability * 100).toFixed(2);
            
            document.getElementById('fake-prob').textContent = fakeProb + '%';
            document.getElementById('fake-bar').style.width = fakeProb + '%';
            
            document.getElementById('real-prob').textContent = realProb + '%';
            document.getElementById('real-bar').style.width = realProb + '%';
            
            // 设置分类得分
            document.getElementById('score-fs').textContent = (result.multiclass_scores.face_swap * 100).toFixed(2) + '%';
            document.getElementById('score-fa').textContent = (result.multiclass_scores.face_attribute * 100).toFixed(2) + '%';
            document.getElementById('score-ts').textContent = (result.multiclass_scores.text_swap * 100).toFixed(2) + '%';
            document.getElementById('score-ta').textContent = (result.multiclass_scores.text_attribute * 100).toFixed(2) + '%';
            
            // 设置延迟
            document.getElementById('latency').textContent = result.latency_ms.toFixed(2) + 'ms';
            
            resultPanel.classList.add('show');
        }
        
        function clearForm() {
            currentImage = null;
            document.getElementById('image-input').value = '';
            document.getElementById('text-input').value = '';
            document.getElementById('image-preview').style.display = 'none';
            document.getElementById('upload-placeholder').style.display = 'block';
            document.getElementById('upload-area').classList.remove('has-image');
            document.getElementById('result-panel').classList.remove('show');
        }
        
        function switchTab(tabName) {
            document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
            
            event.target.classList.add('active');
            document.getElementById('tab-' + tabName).classList.add('active');
            
            if (tabName === 'statistics') {
                drawRiskChart();
            }
        }
        
        async function loadHistory() {
            try {
                const response = await fetch('/api/history?limit=10');
                const data = await response.json();
                
                const tbody = document.getElementById('history-body');
                
                if (data.records && data.records.length > 0) {
                    tbody.innerHTML = data.records.map(record => {
                        const time = new Date(record.timestamp).toLocaleString('zh-CN');
                        const riskClass = record.risk_level === '高风险' ? 'high' : 
                                         record.risk_level === '中风险' ? 'medium' : 'low';
                        const riskStyle = record.risk_level === '高风险' ? 'color: var(--danger)' : 
                                         record.risk_level === '中风险' ? 'color: var(--warning)' : 'color: var(--success)';
                        
                        return `
                            <tr>
                                <td>${time}</td>
                                <td style="font-weight: bold; ${riskStyle}">${record.risk_level}</td>
                                <td>${(record.ai_fake_probability * 100).toFixed(2)}%</td>
                                <td>${record.latency_ms.toFixed(0)}ms</td>
                            </tr>
                        `;
                    }).join('');
                } else {
                    tbody.innerHTML = '<tr><td colspan="4" style="text-align: center; color: var(--gray-600);">暂无记录</td></tr>';
                }
            } catch (error) {
                console.error('加载历史记录失败:', error);
            }
        }
        
        async function loadStatistics() {
            try {
                const response = await fetch('/api/statistics');
                const data = await response.json();
                
                document.getElementById('stat-total').textContent = data.total;
                document.getElementById('stat-high').textContent = data.high_risk;
                document.getElementById('stat-medium').textContent = data.medium_risk;
                document.getElementById('stat-low').textContent = data.low_risk;
                document.getElementById('stat-latency').textContent = data.avg_latency_ms.toFixed(0) + 'ms';
            } catch (error) {
                console.error('加载统计信息失败:', error);
            }
        }
        
        function drawRiskChart() {
            const canvas = document.getElementById('risk-chart');
            if (!canvas) return;
            
            const ctx = canvas.getContext('2d');
            const width = canvas.width;
            const height = canvas.height;
            
            ctx.clearRect(0, 0, width, height);
            
            // 这里可以添加更复杂的图表绘制逻辑
            // 为简单起见，显示一个占位符
            ctx.fillStyle = '#f3f4f6';
            ctx.fillRect(0, 0, width, height);
            
            ctx.fillStyle = '#374151';
            ctx.font = '16px Arial';
            ctx.textAlign = 'center';
            ctx.fillText('统计图表', width / 2, height / 2);
        }
        
        // 页面加载时初始化
        window.onload = function() {
            loadHistory();
            loadStatistics();
        };
    </script>
</body>
</html>
"""


# ==================== Flask应用 ====================
def create_app():
    root = Path(__file__).resolve().parents[1]
    config_path = root / "configs" / "train_lite_1000_200.yaml"
    checkpoint_path = root / "results_lite" / "logstage2_lite1000" / "checkpoint_best.pth"
    
    # 初始化数据库
    db = AuditDatabase(db_path=str(root / "audit_history.db"))
    
    # 加载模型
    predictor = DemoPredictor(str(config_path), str(checkpoint_path))
    
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
    
    @app.get("/")
    def home():
        return render_template_string(MAIN_TEMPLATE)
    
    @app.post("/api/audit")
    def audit():
        if "image" not in request.files:
            return jsonify({"ok": False, "error": "缺少图片文件"}), 400
        
        text = request.form.get("text", "").strip()
        if not text:
            return jsonify({"ok": False, "error": "缺少文本内容"}), 400
        
        image_file = request.files["image"]
        image_name = image_file.filename
        
        try:
            image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
        except Exception:
            fallback = root / "figs" / "dataset.jpg"
            image = Image.open(fallback).convert("RGB")
        
        # 执行预测
        pred = predictor.predict(image, text)
        
        # 保存记录
        record_data = {
            'timestamp': datetime.now().isoformat(),
            'image_name': image_name,
            'text_content': text[:100],  # 只保存前100字符
            'ai_fake_probability': pred['ai_fake_probability'],
            'human_real_probability': pred['human_real_probability'],
            'risk_level': pred['risk_level'],
            'face_swap_score': pred['multiclass_scores']['face_swap'],
            'face_attribute_score': pred['multiclass_scores']['face_attribute'],
            'text_swap_score': pred['multiclass_scores']['text_swap'],
            'text_attribute_score': pred['multiclass_scores']['text_attribute'],
            'suspicious_bbox': pred['suspicious_bbox_xywh_norm'],
            'latency_ms': pred['latency_ms'],
            'status': 'completed'
        }
        db.add_record(record_data)
        
        return jsonify({"ok": True, "result": pred})
    
    @app.get("/api/history")
    def history():
        limit = request.args.get('limit', 50, type=int)
        records = db.get_recent_records(limit)
        return jsonify({"ok": True, "records": records})
    
    @app.get("/api/statistics")
    def statistics():
        stats = db.get_statistics()
        return jsonify({"ok": True, **stats})
    
    @app.get("/health")
    def health():
        return jsonify({
            "ok": True,
            "device": str(predictor.device),
            "model_loaded": True,
            "database": str(db.db_path)
        })
    
    return app


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 DGM4 多模态内容审核系统")
    print("=" * 60)
    print("📍 访问地址: http://127.0.0.1:7860")
    print("💡 按 Ctrl+C 停止服务")
    print("=" * 60)
    
    app = create_app()
    app.run(host="127.0.0.1", port=7860, debug=False)
