# MLOps快速开始指南

## 环境准备

### 1. 安装依赖

```bash
cd mlops
pip install -r requirements.txt
```

### 2. 启动MLOps服务

```bash
docker-compose -f docker-compose.mlops.yml up -d
```

这将启动以下服务：
- Label Studio (http://localhost:8080) - 数据标注
- MLflow (http://localhost:5000) - 实验跟踪
- Prometheus (http://localhost:9090) - 指标收集
- Grafana (http://localhost:3001) - 可视化监控
- MinIO (http://localhost:9001) - 对象存储

## 数据标注流程

### 1. 导入待标注数据

```bash
python labeling/import_data.py \
  --source /path/to/videos \
  --type video \
  --project-name "叉车检测_2024"
```

### 2. 在Label Studio中标注

访问 http://localhost:8080，使用配置好的标注模板进行标注。

### 3. 导出标注结果

```bash
python labeling/export_annotations.py \
  --project-id 1 \
  --output ../datasets/forklift_detection \
  --format YOLO \
  --split
```

## 模型训练

### 1. 完整训练

```bash
python training/train_pipeline.py \
  --config training/configs/yolov8_config.yaml \
  --mode all
```

### 2. 增量训练

```bash
python training/incremental_train.py \
  --base-model runs/train/exp/weights/best.pt \
  --config training/configs/yolov8_config.yaml \
  --mode incremental \
  --data ../datasets/new_data/dataset.yaml
```

### 3. 主动学习

```bash
python training/incremental_train.py \
  --base-model runs/train/exp/weights/best.pt \
  --config training/configs/yolov8_config.yaml \
  --mode active \
  --data /path/to/unlabeled/data \
  --uncertainty-threshold 0.5 \
  --max-samples 1000
```

## 模型版本管理

### 1. 注册模型

```bash
python versioning/model_registry.py \
  --action register \
  --model-name forklift_detector \
  --model-path runs/train/exp/weights/best.pt \
  --version 1.0
```

### 2. 提升到生产环境

```bash
python versioning/model_registry.py \
  --action promote \
  --model-name forklift_detector \
  --version 1.0 \
  --stage Production
```

### 3. 比较模型版本

```bash
python versioning/model_registry.py \
  --action compare \
  --model-name forklift_detector \
  --version 1.0 \
  --version2 1.1
```

## 模型部署

### 1. 部署到生产

```bash
python versioning/deploy_model.py \
  --action deploy \
  --model-name forklift_detector \
  --version 1.0
```

### 2. 金丝雀部署

```bash
python versioning/deploy_model.py \
  --action canary \
  --model-name forklift_detector \
  --version 1.1 \
  --canary-percentage 10
```

### 3. 蓝绿部署

```bash
# 创建蓝绿部署
python versioning/deploy_model.py \
  --action blue-green \
  --model-name forklift_detector \
  --version 1.1

# 切换环境
python versioning/deploy_model.py \
  --action switch \
  --model-name forklift_detector
```

### 4. 回滚

```bash
python versioning/deploy_model.py \
  --action rollback \
  --model-name forklift_detector \
  --version 1.0
```

## 数据集管理

### 1. 创建数据集

```bash
python datasets/dataset_manager.py \
  --action create \
  --name forklift_v1 \
  --source /path/to/data \
  --description "初始数据集"
```

### 2. 列出数据集

```bash
python datasets/dataset_manager.py --action list
```

### 3. 合并数据集

```bash
python datasets/dataset_manager.py \
  --action merge \
  --dataset-ids dataset1_id dataset2_id \
  --name merged_dataset \
  --description "合并后的数据集"
```

### 4. 划分数据集

```bash
python datasets/dataset_manager.py \
  --action split \
  --dataset-id dataset_id
```

## 模型监控

### 1. 查看Grafana仪表盘

访问 http://localhost:3001 (admin/admin)

预配置的仪表盘包括：
- 模型性能监控
- 推理延迟和吞吐量
- 数据漂移检测
- 系统资源使用

### 2. 查看MLflow实验

访问 http://localhost:5000

可以查看：
- 训练实验记录
- 模型版本历史
- 性能指标对比

### 3. Prometheus指标

访问 http://localhost:9090

查询示例：
```promql
# 推理吞吐量
rate(model_inference_total[5m])

# P95延迟
histogram_quantile(0.95, rate(model_inference_duration_seconds_bucket[5m]))

# 平均置信度
model_avg_confidence
```

## 推理服务

### 1. 启动推理服务

```bash
cd training
uvicorn serving.main:app --host 0.0.0.0 --port 8001
```

### 2. 使用API

```bash
# 单张图像预测
curl -X POST "http://localhost:8001/predict" \
  -F "file=@image.jpg" \
  -F "conf_threshold=0.5"

# 批量预测
curl -X POST "http://localhost:8001/predict/batch" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg"

# 获取统计信息
curl "http://localhost:8001/stats"

# 健康检查
curl "http://localhost:8001/health"
```

## 持续学习流程

### 1. 收集新数据

系统自动收集生产环境中的预测数据和反馈。

### 2. 主动学习选择

```bash
python training/incremental_train.py \
  --base-model models/production/best.pt \
  --config training/configs/yolov8_config.yaml \
  --mode active \
  --data /production/data
```

### 3. 标注选中样本

将不确定样本导入Label Studio进行标注。

### 4. 增量训练

```bash
python training/incremental_train.py \
  --base-model models/production/best.pt \
  --config training/configs/yolov8_config.yaml \
  --mode incremental \
  --data datasets/new_labeled_data
```

### 5. 评估和部署

```bash
# 评估新模型
python training/train_pipeline.py \
  --config training/configs/yolov8_config.yaml \
  --mode val \
  --model runs/incremental/exp/weights/best.pt

# 注册和部署
python versioning/model_registry.py \
  --action register \
  --model-name forklift_detector \
  --model-path runs/incremental/exp/weights/best.pt \
  --version 1.1

python versioning/deploy_model.py \
  --action canary \
  --model-name forklift_detector \
  --version 1.1
```

## 故障排查

### MLflow连接失败

```bash
# 检查MLflow服务状态
docker-compose -f docker-compose.mlops.yml ps mlflow

# 查看日志
docker-compose -f docker-compose.mlops.yml logs mlflow
```

### GPU不可用

```bash
# 检查NVIDIA驱动
nvidia-smi

# 检查Docker GPU支持
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

### 数据集路径问题

确保在配置文件中使用绝对路径，或者相对于工作目录的正确路径。

## 最佳实践

1. **定期备份**：定期备份MLflow数据库和模型artifacts
2. **版本控制**：为每个重要的模型版本添加详细的描述和标签
3. **监控告警**：设置Prometheus告警规则，及时发现性能问题
4. **A/B测试**：新模型上线前进行充分的A/B测试
5. **数据质量**：定期检查标注质量，进行数据清洗
6. **持续学习**：建立自动化的持续学习pipeline
