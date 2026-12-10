# 叉车碰撞检测模型训练指南

## 数据集信息
- 总图片数：5,000张
- 类别数：12个
- 格式：YOLOv8
- 压缩包：forklift_dataset.tar.gz

## 云端GPU训练步骤

### 1. 上传数据集
将 `forklift_dataset.tar.gz` 上传到云端GPU服务器

### 2. 解压数据集
```bash
tar -xzf forklift_dataset.tar.gz
cd finaldataset
```

### 3. 安装依赖
```bash
pip install ultralytics opencv-python pillow pyyaml
```

### 4. 验证数据集结构
```bash
ls -la
# 应该看到: images/, labels/, data.yaml
```

### 5. 开始训练（基础版）
```bash
yolo detect train data=data.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16
```

### 6. 开始训练（推荐配置）
```bash
yolo detect train \
  data=data.yaml \
  model=yolov8m.pt \
  epochs=150 \
  imgsz=640 \
  batch=32 \
  patience=20 \
  save=True \
  device=0 \
  workers=8 \
  project=forklift_detection \
  name=exp1
```

### 7. 恢复训练（如果中断）
```bash
yolo detect train resume model=runs/detect/exp1/weights/last.pt
```

### 8. 验证模型
```bash
yolo detect val model=runs/detect/exp1/weights/best.pt data=data.yaml
```

### 9. 测试推理
```bash
yolo detect predict model=runs/detect/exp1/weights/best.pt source=images/ save=True
```

### 10. 导出模型（可选）
```bash
# 导出为ONNX格式
yolo export model=runs/detect/exp1/weights/best.pt format=onnx

# 导出为TensorRT格式（需要GPU）
yolo export model=runs/detect/exp1/weights/best.pt format=engine device=0
```

## 参数说明

- `model`: 预训练模型（yolov8n/s/m/l/x，越大越准确但越慢）
- `epochs`: 训练轮数
- `imgsz`: 输入图像大小
- `batch`: 批次大小（根据GPU显存调整）
- `patience`: 早停耐心值
- `device`: GPU设备编号（0表示第一块GPU）
- `workers`: 数据加载线程数

## 模型选择建议

| 模型 | 参数量 | 速度 | 精度 | 推荐场景 |
|------|--------|------|------|----------|
| yolov8n | 3.2M | 最快 | 较低 | 边缘设备、实时性要求高 |
| yolov8s | 11.2M | 快 | 中等 | 平衡性能 |
| yolov8m | 25.9M | 中等 | 较高 | 推荐使用 |
| yolov8l | 43.7M | 慢 | 高 | 精度优先 |
| yolov8x | 68.2M | 最慢 | 最高 | 最高精度需求 |

## 训练监控

训练过程中会在 `runs/detect/exp1/` 目录生成：
- `weights/best.pt` - 最佳模型
- `weights/last.pt` - 最后一轮模型
- `results.png` - 训练曲线
- `confusion_matrix.png` - 混淆矩阵
- `val_batch*.jpg` - 验证样本可视化

## 下载训练结果

训练完成后，下载以下文件：
```bash
# 打包训练结果
tar -czf training_results.tar.gz runs/detect/exp1/

# 或只下载模型文件
cp runs/detect/exp1/weights/best.pt ./forklift_best.pt
```

## 常见问题

1. **显存不足**：减小 `batch` 或 `imgsz`
2. **训练过慢**：增加 `workers` 或使用更小的模型
3. **过拟合**：增加数据增强或减少 `epochs`
4. **欠拟合**：增加 `epochs` 或使用更大的模型
