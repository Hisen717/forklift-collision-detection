# 智川云 YOLOv8 训练指南

## 概述

本目录包含在智川云平台上训练YOLOv8叉车碰撞检测模型的完整方案。

**云平台**: 智川云 (https://gpuhome.cc/)
**推荐配置**: RTX 3090 (四川) ¥0.99/时
**预算**: ¥500 (约505小时)
**目标**: mAP@0.5 > 0.7, 推理速度 > 30 FPS

## 目录结构

```
cloud_training/
├── setup_zhichuan.sh         # 环境配置脚本
├── train.py                  # 训练脚本
├── upload_data.sh            # 数据上传脚本
├── requirements.txt          # Python依赖
├── configs/
│   ├── yolov8n.yaml         # 模型配置
│   ├── hyp.yaml             # 超参数配置
│   └── forklift.yaml        # 数据集配置
└── utils/
    ├── cost_tracker.py      # 成本追踪
    └── monitor.py           # 训练监控
```

## 快速开始

### 1. 创建智川云实例

1. 访问 https://gpuhome.cc/
2. 选择配置: RTX 3090 (四川) ¥0.99/时
3. 镜像: PyTorch 2.0 + CUDA 11.8
4. 启动实例并记录SSH信息

### 2. 配置环境

SSH登录到智川云实例:

```bash
ssh root@your-instance-ip
```

上传并运行配置脚本:

```bash
# 上传setup_zhichuan.sh到实例
scp setup_zhichuan.sh root@your-instance-ip:~/

# 运行配置脚本
chmod +x setup_zhichuan.sh
./setup_zhichuan.sh
```

### 3. 上传数据集

在本地机器上运行:

```bash
# 编辑upload_data.sh，设置正确的远程主机地址
vim upload_data.sh

# 运行上传脚本
chmod +x upload_data.sh
./upload_data.sh
```

或手动上传:

```bash
# 压缩数据集
tar -czf forklift_dataset.tar.gz -C ./data .

# 上传
scp forklift_dataset.tar.gz root@your-instance-ip:~/

# SSH登录并解压
ssh root@your-instance-ip
mkdir -p ~/forklift-training/data
cd ~/forklift-training/data
tar -xzf ~/forklift_dataset.tar.gz
```

### 4. 上传训练代码

```bash
# 上传整个cloud_training目录
scp -r cloud_training root@your-instance-ip:~/forklift-training/
```

### 5. 开始训练

```bash
cd ~/forklift-training/cloud_training

# 基础训练
python train.py \
    --data configs/forklift.yaml \
    --model yolov8n.pt \
    --epochs 150 \
    --batch 16 \
    --imgsz 640

# 自定义配置
python train.py \
    --data configs/forklift.yaml \
    --model yolov8n.pt \
    --epochs 200 \
    --batch 32 \
    --imgsz 640 \
    --patience 50 \
    --cost-per-hour 0.99 \
    --max-cost 500
```

### 6. 监控训练

在另一个终端启动TensorBoard:

```bash
ssh root@your-instance-ip
cd ~/forklift-training/cloud_training
tensorboard --logdir=runs/train --host=0.0.0.0 --port=6006
```

然后在浏览器访问: `http://your-instance-ip:6006`

### 7. 断点续训

如果训练中断，可以从checkpoint恢复:

```bash
python train.py \
    --resume runs/train/forklift_yolov8n/weights/last.pt \
    --epochs 150
```

## 训练策略

### 模型选择

- **YOLOv8n**: 最轻量级，速度最快，适合边缘部署
- 参数量: 3.2M
- FLOPs: 8.7G
- 推理速度: 80+ FPS (RTX 3090)

### 优化技术

1. **混合精度训练 (FP16)**
   - 减少显存占用 ~50%
   - 加速训练 ~2x
   - 几乎无精度损失

2. **预训练权重**
   - 使用COCO预训练的yolov8n.pt
   - 加速收敛，提高精度

3. **早停机制**
   - patience=50
   - 防止过拟合，节省成本

4. **学习率调度**
   - 余弦退火 (cos_lr)
   - warmup_epochs=3

5. **数据增强**
   - Mosaic, RandAugment
   - 适配工业场景

### 超参数配置

详见 `configs/hyp.yaml`:

- 学习率: 0.001 → 0.00001
- 批次大小: 16-32 (根据显存)
- 图像大小: 640x640
- 优化器: AdamW
- 权重衰减: 0.0005

## 成本控制

### 成本追踪

训练脚本自动追踪成本:

- 实时显示当前成本
- 估算总成本
- 预算超限警告
- 生成成本报告

### 成本优化建议

1. **使用YOLOv8n** (最轻量级)
2. **启用混合精度** (--amp)
3. **合理设置早停** (--patience 50)
4. **避免过度训练** (150-200 epochs足够)
5. **使用tmux/screen** (防止SSH断开)

### 预算估算

| 配置 | 训练时间 | 成本 |
|------|---------|------|
| 150 epochs, batch=16 | ~20小时 | ~¥20 |
| 200 epochs, batch=32 | ~30小时 | ~¥30 |
| 完整训练+验证 | ~40小时 | ~¥40 |

**预算充足**: ¥500可支持多次实验和超参数调优

## 训练监控

### 实时监控

训练脚本自动显示:

- 训练/验证损失
- mAP@0.5, mAP@0.5:0.95
- Precision, Recall
- 训练进度和ETA
- 成本统计
- 系统资源使用

### TensorBoard

可视化训练曲线:

```bash
tensorboard --logdir=runs/train --host=0.0.0.0 --port=6006
```

### 日志文件

- `runs/train/forklift_yolov8n/results.csv`: 训练指标
- `runs/train/forklift_yolov8n/cost_report.json`: 成本报告
- `runs/train/forklift_yolov8n/training_summary.json`: 训练摘要
- `runs/train/forklift_yolov8n/system_stats.json`: 系统统计

## 输出文件

训练完成后生成:

```
runs/train/forklift_yolov8n/
├── weights/
│   ├── best.pt              # 最佳模型
│   └── last.pt              # 最后checkpoint
├── results.csv              # 训练指标
├── results.png              # 指标曲线图
├── confusion_matrix.png     # 混淆矩阵
├── val_batch0_pred.jpg      # 验证预测示例
├── cost_report.json         # 成本报告
├── training_summary.json    # 训练摘要
└── system_stats.json        # 系统统计
```

## 下载模型

训练完成后下载模型:

```bash
# 下载最佳模型
scp root@your-instance-ip:~/forklift-training/cloud_training/runs/train/forklift_yolov8n/weights/best.pt ./

# 下载所有结果
scp -r root@your-instance-ip:~/forklift-training/cloud_training/runs/train/forklift_yolov8n ./results/
```

## 故障排除

### 显存不足

```bash
# 减小批次大小
python train.py --batch 8

# 减小图像大小
python train.py --imgsz 512
```

### SSH断开

使用tmux保持会话:

```bash
# 创建会话
tmux new -s training

# 运行训练
python train.py ...

# 分离会话: Ctrl+B, D
# 重新连接: tmux attach -t training
```

### 训练速度慢

```bash
# 检查GPU使用
nvidia-smi

# 检查数据加载
# 增加workers (在train.py中修改)
```

## 最佳实践

1. **使用tmux/screen**: 防止SSH断开导致训练中断
2. **定期检查**: 每天查看训练进度和成本
3. **保存checkpoint**: 定期下载重要checkpoint
4. **监控资源**: 确保GPU充分利用
5. **记录实验**: 保存超参数和结果

## 联系支持

- 智川云文档: https://gpuhome.cc/docs
- 智川云客服: 平台内工单系统
- YOLOv8文档: https://docs.ultralytics.com/

## 许可证

本项目遵循MIT许可证。
