# DGM4 本地SaaS内容审核系统 - 使用指南

## 📖 系统概述

本系统是基于轻量化HAMMER模型的多模态内容一致性检测平台，支持：
- ✅ 单条内容审核（图片+文本）
- ✅ 审核历史记录
- ✅ 实时统计分析
- ✅ 结果可视化展示
- ✅ 内存优化管理

## 🚀 快速开始

### 方式一：一键启动（推荐）
```bash
# Windows系统
cd saas_demo
start.bat
```

### 方式二：手动启动
```bash
# 1. 进入项目目录
cd e:\git\DGM4\MultiModal-DeepFake-local

# 2. 安装依赖（首次运行）
pip install -r requirements.txt

# 3. 启动服务
python saas_demo\app_enhanced.py
```

### 访问系统
打开浏览器访问：http://127.0.0.1:7860

## 📋 功能说明

### 1. 单条内容审核
1. 点击上传区域或拖拽上传图片
2. 输入需要审核的文本内容
3. 点击"开始审核"按钮
4. 查看审核结果

### 2. 审核结果展示
- **风险等级**: 高风险/中风险/低风险
- **AI生成概率**: 内容为AI生成的可能性
- **真实概率**: 内容为真实的可能性
- **分类得分**:
  - 人脸替换 (Face Swap)
  - 人脸属性修改 (Face Attribute)
  - 文本替换 (Text Swap)
  - 文本属性修改 (Text Attribute)
- **处理时间**: 模型推理耗时

### 3. 审核历史
- 查看最近50条审核记录
- 显示时间、风险等级、AI概率、延迟等信息
- 支持统计分析视图

### 4. 统计面板
- 总审核数
- 高风险数量
- 中风险数量
- 低风险数量
- 平均延迟

## 🔧 技术特性

### 内存优化
1. **模型量化**: 使用轻量化模型（~500MB）
2. **垃圾回收**: 定期清理内存
3. **缓存管理**: LRU缓存策略
4. **GPU优化**: 推理后自动释放GPU内存

### 性能指标
- 单条审核: < 2秒
- 内存占用: < 1GB
- 支持并发: 2-5用户

### 数据存储
- SQLite数据库
- 自动创建表结构
- 支持历史记录查询

## 📁 项目结构

```
saas_demo/
├── app.py                    # 原始版本
├── app_enhanced.py          # 增强版本（推荐使用）
├── batch_audit.py           # 批量审核模块
├── start.bat                # Windows启动脚本
└── README.md                # 本文档

数据库文件:
└── audit_history.db         # 审核历史数据库（自动生成）
```

## 🎨 界面特色

### 现代化设计
- 渐变色背景
- 卡片式布局
- 响应式设计
- 平滑动画效果

### 用户体验
- 拖拽上传图片
- 实时预览
- 加载动画
- 风险等级颜色标识
- 概率进度条展示

## 🔍 API接口

### 1. 审核接口
```
POST /api/audit
Content-Type: multipart/form-data

参数:
- image: 图片文件
- text: 文本内容

响应:
{
  "ok": true,
  "result": {
    "ai_fake_probability": 0.85,
    "human_real_probability": 0.15,
    "risk_level": "高风险",
    "multiclass_scores": {...},
    "suspicious_bbox_xywh_norm": [...],
    "latency_ms": 1234.5
  }
}
```

### 2. 历史记录接口
```
GET /api/history?limit=50

响应:
{
  "ok": true,
  "records": [...]
}
```

### 3. 统计信息接口
```
GET /api/statistics

响应:
{
  "ok": true,
  "total": 100,
  "high_risk": 20,
  "medium_risk": 30,
  "low_risk": 50,
  "avg_latency_ms": 1234.5
}
```

### 4. 健康检查接口
```
GET /health

响应:
{
  "ok": true,
  "device": "cuda",
  "model_loaded": true,
  "database": "path/to/audit_history.db"
}
```

## ⚙️ 配置说明

### 模型配置
配置文件位于: `configs/train_lite_1000_200.yaml`

### 检查点路径
模型权重位于: `results_lite/logstage2_lite1000/checkpoint_best.pth`

### 端口配置
默认端口: 7860
修改方法: 编辑 `app_enhanced.py` 最后一行

## 🐛 常见问题

### 1. 启动失败
**问题**: 提示缺少依赖
**解决**: 运行 `pip install -r requirements.txt`

### 2. 模型加载失败
**问题**: 找不到检查点文件
**解决**: 确保已训练模型或下载预训练权重

### 3. 内存不足
**问题**: 运行时内存占用过高
**解决**: 
- 使用CPU模式（自动切换）
- 减少并发请求
- 重启服务

### 4. 审核速度慢
**问题**: 响应时间过长
**解决**:
- 使用GPU加速
- 检查硬件配置
- 优化模型配置

## 📊 性能优化建议

### 硬件要求
- **最低配置**: 4GB RAM, CPU
- **推荐配置**: 8GB RAM, GPU (4GB+ VRAM)
- **最佳配置**: 16GB RAM, GPU (8GB+ VRAM)

### 软件优化
1. 使用Python 3.8+
2. 安装CUDA版本PyTorch（如有GPU）
3. 定期清理数据库记录
4. 限制历史记录数量

## 🔮 未来规划

### 短期目标
- [ ] 批量审核功能完善
- [ ] 导出审核报告
- [ ] 用户管理
- [ ] 审核规则配置

### 长期目标
- [ ] 支持视频审核
- [ ] 支持音频审核
- [ ] 云端部署
- [ ] API网关

## 📞 技术支持

如有问题，请查看：
1. 项目README
2. 技术路线文档
3. 日志输出信息

## 📄 许可证

本项目基于原项目LICENSE继续使用。
