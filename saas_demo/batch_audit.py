"""
DGM4 批量审核功能模块
支持多文件上传、异步处理、进度跟踪
"""
import io
import os
import sys
import time
import uuid
import json
import threading
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

import torch
from PIL import Image
from flask import Blueprint, request, jsonify

batch_bp = Blueprint('batch', __name__)


class BatchJob:
    """批量审核任务"""
    
    def __init__(self, job_id: str, items: List[Dict]):
        self.job_id = job_id
        self.items = items
        self.total = len(items)
        self.completed = 0
        self.failed = 0
        self.results = []
        self.status = 'pending'  # pending, processing, completed, failed
        self.created_at = datetime.now().isoformat()
        self.started_at = None
        self.completed_at = None
    
    def to_dict(self):
        return {
            'job_id': self.job_id,
            'total': self.total,
            'completed': self.completed,
            'failed': self.failed,
            'status': self.status,
            'progress': round(self.completed / self.total * 100, 2) if self.total > 0 else 0,
            'created_at': self.created_at,
            'started_at': self.started_at,
            'completed_at': self.completed_at,
            'results': self.results[:10]  # 只返回前10个结果
        }


# 全局任务存储（实际生产环境应使用Redis或数据库）
batch_jobs: Dict[str, BatchJob] = {}


def process_batch_job(job: BatchJob, predictor, db):
    """处理批量审核任务（在后台线程中运行）"""
    job.status = 'processing'
    job.started_at = datetime.now().isoformat()
    
    for idx, item in enumerate(job.items):
        try:
            # 加载图片
            image_path = item.get('image_path')
            text = item.get('text', '')
            
            if not image_path or not text:
                job.failed += 1
                continue
            
            image = Image.open(image_path).convert("RGB")
            
            # 执行预测
            pred = predictor.predict(image, text)
            
            # 保存结果
            result = {
                'index': idx,
                'image_name': Path(image_path).name,
                'text': text[:50],
                'result': pred,
                'status': 'success'
            }
            job.results.append(result)
            job.completed += 1
            
            # 保存到数据库
            record_data = {
                'timestamp': datetime.now().isoformat(),
                'image_name': Path(image_path).name,
                'text_content': text[:100],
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
            
        except Exception as e:
            job.failed += 1
            job.results.append({
                'index': idx,
                'error': str(e),
                'status': 'failed'
            })
    
    job.status = 'completed'
    job.completed_at = datetime.now().isoformat()


@batch_bp.route('/api/batch/submit', methods=['POST'])
def submit_batch():
    """提交批量审核任务"""
    if 'images' not in request.files:
        return jsonify({"ok": False, "error": "缺少图片文件"}), 400
    
    text = request.form.get('text', '').strip()
    if not text:
        return jsonify({"ok": False, "error": "缺少文本内容"}), 400
    
    files = request.files.getlist('images')
    if len(files) == 0:
        return jsonify({"ok": False, "error": "没有选择文件"}), 400
    
    if len(files) > 20:
        return jsonify({"ok": False, "error": "最多支持20个文件"}), 400
    
    # 创建临时目录
    temp_dir = Path(__file__).parent / 'temp' / f'batch_{uuid.uuid4().hex[:8]}'
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存文件
    items = []
    for file in files:
        if file.filename:
            file_path = temp_dir / file.filename
            file.save(str(file_path))
            items.append({
                'image_path': str(file_path),
                'text': text
            })
    
    # 创建任务
    job_id = f'batch_{uuid.uuid4().hex[:12]}'
    job = BatchJob(job_id, items)
    batch_jobs[job_id] = job
    
    # 在后台线程中处理
    from saas_demo.app_enhanced import create_app
    # 注意：这里需要获取predictor和db实例，实际实现时需要调整
    
    # 暂时返回成功，实际处理需要在app中实现
    return jsonify({
        "ok": True,
        "job_id": job_id,
        "message": f"已提交批量审核任务，共{len(items)}个文件"
    })


@batch_bp.route('/api/batch/status/<job_id>', methods=['GET'])
def batch_status(job_id):
    """查询批量审核任务状态"""
    job = batch_jobs.get(job_id)
    if not job:
        return jsonify({"ok": False, "error": "任务不存在"}), 404
    
    return jsonify({
        "ok": True,
        "job": job.to_dict()
    })


@batch_bp.route('/api/batch/results/<job_id>', methods=['GET'])
def batch_results(job_id):
    """获取批量审核任务结果"""
    job = batch_jobs.get(job_id)
    if not job:
        return jsonify({"ok": False, "error": "任务不存在"}), 404
    
    if job.status != 'completed':
        return jsonify({
            "ok": False,
            "error": f"任务尚未完成，当前状态: {job.status}"
        }), 400
    
    return jsonify({
        "ok": True,
        "job": job.to_dict(),
        "results": job.results
    })
