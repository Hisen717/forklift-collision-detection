# MLOps 机器学习运维体系

叉车碰撞检测系统的完整MLOps流程，包括数据标注、模型训练、版本管理、监控和持续学习。

## 目录结构

```
mlops/
├── labeling/          # 数据标注工具和配置
├── training/          # 训练pipeline
├── monitoring/        # 模型性能监控
├── versioning/        # 模型版本管理
├── datasets/          # 数据集管理工具
└── docker-compose.mlops.yml  # MLOps服务编排
```

## 快速开始

### 1. 启动MLOps服务

```bash
cd mlops
docker-compose -f docker-compose.mlops.yml up -d
```

服务包括：
- Label Studio (端口 8080): 数据标注平台
- MLflow (端口 5000): 模型版本管理和实验跟踪
- Prometheus (端口 9090): 指标收集
- Grafana (端口 3001): 可视化监控

### 2. 数据标注流程

```bash
# 导入待标注数据
python labeling/import_data.py --source /path/to/videos

# 导出标注结果
python labeling/export_annotations.py --output datasets/annotations
```

### 3. 训练模型

```bash
# 完整训练pipeline
python training/train_pipeline.py --config training/configs/yolov8_config.yaml

# 增量训练
python training/incremental_train.py --base-model models/v1.0
```

### 4. 模型部署

```bash
# 注册模型到MLflow
python versioning/register_model.py --model-path models/best.pt --version 1.1

# 部署到生产环境
python versioning/deploy_model.py --model-version 1.1 --stage production
```

## 核心功能

### 数据标注
- Label Studio集成，支持视频和图像标注
- 自定义标注模板（边界框、关键点、分割）
- 标注质量控制和审核流程

### 模型训练
- 自动化数据增强
- 分布式训练支持
- 超参数优化
- 训练进度监控

### 版本管理
- MLflow实验跟踪
- 模型版本控制
- 模型注册表
- A/B测试支持

### 性能监控
- 实时推理性能监控
- 模型准确率跟踪
- 数据漂移检测
- 告警机制

### 持续学习
- 主动学习策略
- 在线学习更新
- 自动重训练触发
- 模型性能回归测试
