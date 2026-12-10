# 智川云训练方案 - 技术文档

## 方案概述

本方案为叉车碰撞检测项目提供完整的云端训练解决方案，针对智川云平台优化，实现成本可控的高效训练。

## 核心特性

### 1. 成本优化
- **实时成本追踪**: 精确监控训练成本
- **预算控制**: 自动预警和成本估算
- **混合精度训练**: 减少50%显存占用，加速2倍
- **早停机制**: 防止过拟合，节省训练时间

### 2. 训练监控
- **实时指标**: mAP、Precision、Recall
- **系统监控**: CPU、内存、GPU使用率
- **TensorBoard**: 可视化训练曲线
- **自动日志**: 完整的训练记录

### 3. 可靠性
- **断点续训**: 支持从checkpoint恢复
- **自动保存**: 定期保存最佳模型
- **错误处理**: 优雅的异常处理
- **tmux支持**: 防止SSH断开

## 技术架构

### 训练流程

```
数据准备 → 环境配置 → 模型训练 → 验证评估 → 模型导出
    ↓          ↓          ↓          ↓          ↓
 上传数据   安装依赖   成本追踪   指标监控   下载模型
```

### 模型配置

**YOLOv8n 架构**:
- Backbone: CSPDarknet (depth=0.33, width=0.25)
- Neck: PANet
- Head: Decoupled Head
- 参数量: 3.2M
- FLOPs: 8.7G

### 优化策略

1. **混合精度训练 (AMP)**
   ```python
   amp: True  # 启用FP16
   ```
   - 显存占用: 减少50%
   - 训练速度: 提升2x
   - 精度损失: <0.5%

2. **学习率调度**
   ```python
   lr0: 0.001        # 初始学习率
   lrf: 0.01         # 最终学习率
   cos_lr: True      # 余弦退火
   warmup_epochs: 3  # 预热轮数
   ```

3. **数据增强**
   ```python
   mosaic: 1.0           # Mosaic增强
   auto_augment: randaugment
   hsv_h: 0.015          # 色调
   hsv_s: 0.7            # 饱和度
   hsv_v: 0.4            # 明度
   fliplr: 0.5           # 左右翻转
   ```

4. **早停机制**
   ```python
   patience: 50  # 50轮无改进则停止
   ```

## 成本分析

### 训练成本估算

| 场景 | 配置 | 时间 | 成本 |
|------|------|------|------|
| 快速验证 | 50 epochs, batch=16 | ~8h | ~¥8 |
| 标准训练 | 150 epochs, batch=16 | ~20h | ~¥20 |
| 完整训练 | 200 epochs, batch=32 | ~30h | ~¥30 |
| 超参数调优 | 5次实验 | ~100h | ~¥100 |

### 成本优化建议

1. **使用YOLOv8n**: 比YOLOv8s快3倍
2. **启用混合精度**: 节省50%时间
3. **合理批次大小**: batch=16-32最优
4. **早停机制**: 避免无效训练
5. **预训练权重**: 加速收敛

### 预算分配

总预算 ¥500 建议分配:
- 基线训练: ¥50 (1次)
- 超参数调优: ¥200 (5-10次)
- 最终训练: ¥100 (2-3次)
- 预留: ¥150 (应急)

## 性能指标

### 目标指标

| 指标 | 目标值 | 说明 |
|------|--------|------|
| mAP@0.5 | > 0.7 | 主要评估指标 |
| mAP@0.5:0.95 | > 0.5 | 严格评估 |
| Precision | > 0.75 | 减少误报 |
| Recall | > 0.7 | 减少漏检 |
| 推理速度 | > 30 FPS | 实时性要求 |

### 预期性能

基于YOLOv8n在类似任务上的表现:
- mAP@0.5: 0.72-0.78
- mAP@0.5:0.95: 0.52-0.58
- 推理速度: 80+ FPS (RTX 3090)
- 模型大小: 6.2 MB

## 使用指南

### 环境配置

```bash
# 1. SSH登录智川云
ssh root@your-instance-ip

# 2. 运行配置脚本
chmod +x setup_zhichuan.sh
./setup_zhichuan.sh

# 3. 验证环境
python3 -c "import torch; print(torch.cuda.is_available())"
```

### 数据准备

```bash
# 数据集结构
data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/

# 上传数据
./upload_data.sh
```

### 训练命令

```bash
# 基础训练
python train.py \
    --data configs/forklift.yaml \
    --model yolov8n.pt \
    --epochs 150 \
    --batch 16

# 高级配置
python train.py \
    --data configs/forklift.yaml \
    --model yolov8n.pt \
    --epocn    --batch 32 \
    --imgsz 640 \
    --patience 50 \
    --cost-per-hour 0.99 \
    --max-cost 500 \
    --project runs/train \
    --name forklift_yolov8n

# 断点续训
python train.py \
    --resume runs/train/forklift_yolov8n/weights/last.pt \
    --epochs 150
```

### 监控训练

```bash
# TensorBoard
tensorboard --logdir=runs/train --host=0.0.0.0 --port=6006

# 实时日志
tail -f runs/train/forklift_yolov8n/train.log

# 成本查看
cat runs/train/forklift_yolov8n/cost_report.json
```

## 故障排除

### 常见问题

1. **显存不足 (OOM)**
   ```bash
   # 解决方案
   python train.py --batch 8 --imgsz 512
   ```

2. **训练速度慢**
   ```bash
   # 检查GPU利用率
   nvidia-smi

   # 确保启用AMP
   python train.py --amp
   ```

3. **SSH断开**
   ```bash
   # 使用tmux
   tmux new -s training
   python train.py ...
   # Ctrl+B, D 分离
   ```

4. **数据加载慢**
   - 检查数据集是否在本地SSD
   - 增加数据加载workers

### 调试技巧

```bash
# 快速验证（1个epoch）
python train.py --epochs 1 --batch 4

# 检查数据集
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').val(data='configs/forklift.yaml')"

# 查看GPU信息
nvidia-smi -l 1
```

## 最佳实践

### 训练前

1. ✅ 验证数据集格式和标注质量
2. ✅ 检查GPU和环境配置
3. ✅ 设置合理的超参数
4. ✅ 启动tmux会话
5. ✅ 配置TensorBoard

### 训练中

1. ✅ 定期检查训练进度
2. ✅ 监控成本和预算
3. ✅ 观察验证指标趋势
4. ✅ 及时调整超参数
5. ✅ 保存重要checkpoint

### 训练后

1. ✅ 验证最佳模型性能
2. ✅ 下载模型和日志
3. ✅ 分析训练曲线
4. ✅ 记录实验结果
5. ✅ 清理云端资源

## 输出文件说明

```
runs/train/forklift_yolov8n/
├── weights/
│   ├── best.pt                    # 最佳模型（mAP最高）
│   └── last.pt                    # 最后checkpoint
├── results.csv                    # 训练指标CSV
├── results.png                    # 指标曲线图
├── confusion_matrix.png           # 混淆矩阵
├── confusion_matrix_normalized.png
├── F1_curve.png                   # F1曲线
├── P_curve.png                    # Precision曲线
├── R_curve.png                    # Recall曲线
├── PR_curve.png                   # PR曲线
├── val_batch0_pred.jpg            # 验证预测示例
├── val_batch0_labels.jpg          # 验证标签示例
├── cost_report.json               # 成本报告
├── training_summary.json          # 训练摘要
└── system_stats.json              # 系统统计
```

## 下一步

训练完成后:

1. **模型验证**: 在测试集上评估
2. *型导出**: 转换为ONNX/TensorRT
3. **边缘部署**: 部署到Jetson设备
4. **性能优化**: 量化和剪枝
5. **系统集成**: 集成到完整系统

## 技术支持

- 智川云文档: https://gpuhome.cc/docs
- YOLOv8文档: https://docs.ultralytics.com/
- 项目仓库: [GitHub链接]

## 更新日志

- 2026-03-03: 初始版本
  - 完整的训练脚本
  - 成本追踪系统
  - 训练监控工具
  - 详细文档

---

**作者**: 云训练专家
**版本**: 1.0.0
**更新**: 2026-03-03
