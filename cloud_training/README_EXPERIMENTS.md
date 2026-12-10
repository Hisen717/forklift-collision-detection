# 批量训练实验指南

## 概述

本批量训练系统设计用于快速对比10个不同的模型配置，目标是提升叉车碰撞检测的**召回率**和**mAP50-95**。

**当前性能问题**:
- 召回率: 45.7% (偏低，漏检较多)
- mAP50-95: 40.0% (定位精度不足)
- 精确率: 98.2% (很高，但过于保守)

**优化目标**:
- 召回率: 60%+ (提升30%)
- mAP50-95: 50%+ (提升25%)
- 保持精确率: 90%+

---

## 10个实验配置说明

### 实验1: YOLOv8n基线 (exp01_yolov8n_baseline)
- **目的**: 复现当前训练结果，作为对比基准
- **配置**: 标准YOLOv8n，AdamW优化器，标准数据增强
- **预期**: 召回率~45%, mAP50-95~40%

### 实验2: YOLOv8s更大模型 (exp02_yolov8s_larger)
- **目的**: 通过增加模型容量提升性能
- **配置**: YOLOv8s (参数量3倍于YOLOv8n)
- **预期**: 召回率+5%, mAP50-95+3%
- **代价**: 推理速度降低30%

### 实验3: Focal Loss (exp03_focal_loss)
- **目的**: 解决类别不平衡，提升召回率
- **配置**: 增加分类损失权重 (cls=1.0)
- **预期**: 召回率+8%, 精确率可能略降
- **原理**: 让模型更关注难分类样本

### 实验4: 强数据增强 (exp04_heavy_augmentation)
- **目的**: 通过多样化训练数据提升泛化能力
- **配置**: Mosaic + MixUp + CopyPaste + 强几何变换
- **预期**: 召回率+6%, mAP50-95+4%
- **原理**: 模拟更多场景变化

### 实验5: 多尺度训练 (exp05_multiscale)
- **目的**: 提升不同尺寸目标的检测能力
- **配置**: 更大的尺度变化范围 (scale=0.9)
- **预期**: mAP50-95+3%, 对小目标效果更好

### 实验6: SGD优化器 (exp06_sgd_optimizer)
- **目的**: 对比传统优化器与AdamW
- **配置**: SGD + Momentum + 余弦退火
- **预期**: 可能更稳定，但收敛较慢

### 实验7: 高分辨率输入 (exp07_high_resolution)
- **目的**: 提升小目标和远距离目标检测
- **配置**: imgsz=800 (vs 640)
- **预期**: 召回率+4%, mAP50-95+5%
- **代价**: 训练时间+40%, 显存占用+50%

### 实验8: 降低置信度阈值 (exp08_lower_conf_threshold)
- **目的**: 直接提升召回率
- **配置**: 降低分类损失权重 (cls=0.3)
- **预期**: 召回率+10%, 精确率可能降至85%
- **适用**: 宁可误报也不能漏报的场景

### 实验9: YOLOv8m中等模型 (exp09_yolov8m_medium)
- **目的**: 平衡精度和速度
- **配置**: YOLOv8m (参数量5倍于YOLOv8n)
- **预期**: 召回率+7%, mAP50-95+6%
- **代价**: 推理速度降低50%

### 实验10: 长周期训练 (exp10_long_training)
- **目的**: 充分收敛，挖掘模型潜力
- **配置**: epochs=200, patience=80
- **预期**: 召回率+3%, mAP50-95+2%
- **代价**: 训练时间+33%

---

## 使用方法

### 1. 准备环境

确保你在云GPU环境（如AutoDL、恒源云）中，并已安装依赖：

```bash
cd ~/forklift-training/cloud_training
pip install ultralytics pandas pyyaml
```

### 2. 验证数据集

确保数据集已上传并配置正确：

```bash
# 检查数据集路径
cat configs/forklift.yaml

# 验证数据集存在
ls -lh ../data/train/images/ | head
ls -lh ../data/val/images/ | head
```

### 3. 运行所有实验（顺序执行）

```bash
# 运行全部10个实验
python run_experiments.py --data configs/forklift.yaml --output experiments

# 预计总耗时: 20-30小时 (RTX 3090)
# 预计成本: ¥20-30 (按¥0.99/小时计算)
```

### 4. 运行指定实验

```bash
# 只运行实验3和实验4
python run_experiments.py \
    --data configs/forklift.yaml \
    --output experiments \
    --experiments exp03_focal_loss exp04_heavy_augmentation

# 只运行大模型实验
python run_experiments.py \
    --data configs/forklift.yaml \
    --output experiments \
    --experiments exp02_yolov8s_larger exp09_yolov8m_medium
```

### 5. 后台运行（推荐）

使用`nohup`或`screen`在后台运行，避免SSH断开导致中断：

```bash
# 使用nohup
nohup python run_experiments.py --data configs/forklift.yaml --output experiments > experiments.log 2>&1 &

# 查看日志
tail -f experiments.log

# 或使用screen
screen -S experiments
python run_experiments.py --data configs/forklift.yaml --output experiments
# 按 Ctrl+A+D 分离会话
# screen -r experiments  # 重新连接
```

---

## 输出结果

### 目录结构

```
experiments/
├── exp01_yolov8n_baseline/
│   ├── weights/
│   │   ├── best.pt          # 最佳权重
│   │   └── last.pt          # 最后权重
│   ├── results.csv          # 训练曲线数据
│   ├── results.png          # 训练曲线图
│   └── confusion_matrix.png # 混淆矩阵
├── exp02_yolov8s_larger/
│   └── ...
├── ...
├── experiment_results.json   # 所有实验结果（JSON）
├── comparison_report.csv     # 对比报告（CSV）
└── EXPERIMENT_REPORT.md      # 详细分析报告（Markdown）
```

### 对比报告示例

`comparison_report.csv` 包含以下字段：

| 字段 | 说明 |
|------|------|
| experiment_id | 实验ID |
| description | 实验描述 |
| model | 模型名称 |
| recall | 召回率 |
| precision | 精确率 |
| mAP50 | mAP@0.5 |
| mAP50_95 | mAP@0.5:0.95 |
| training_time_hours | 训练时长（小时）|
| weights_path | 权重文件路径 |

### 查看结果

```bash
# 查看CSV报告
cat experiments/comparison_report.csv

# 查看Markdown报告
cat experiments/EXPERIMENT_REPORT.md

# 查看最佳模型
ls -lh experiments/*/weights/best.pt
```

---

## 成本估算

基于RTX 3090 (¥0.99/小时):

| 实验 | 预计时长 | 预计成本 |
|------|----------|----------|
| exp01 (YOLOv8n, 150 epochs) | 2.0h | ¥2.0 |
| exp02 (YOLOv8s, 150 epochs) | 3.0h | ¥3.0 |
| exp03 (Focal Loss) | 2.0h | ¥2.0 |
| exp04 (Heavy Aug) | 2.5h | ¥2.5 |
| exp05 (Multiscale) | 2.0h | ¥2.0 |
| exp06 (SGD) | 2.0h | ¥2.0 |
| exp07 (High Res) | 3.5h | ¥3.5 |
| exp08 (Lower Conf) | 2.0h | ¥2.0 |
| exp09 (YOLOv8m) | 4.0h | ¥4.0 |
| exp10 (Long Training) | 2.7h | ¥2.7 |
| **总计** | **~26h** | **¥26** |

**实际成本可能更低**，因为：
1. 早停机制会提前结束训练
2. 部分实验可能收敛更快
3. 可以选择性运行部分实验

---

## 常见问题

### Q1: 训练中断了怎么办？

脚本会自动保存每个实验的结果。重新运行时，已完成的实验会被跳过（如果使用`exist_ok=True`）。

### Q2: 显存不足怎么办？

减小batch size：
- YOLOv8n: batch=16 → 12
- YOLOv8s: batch=12 → 8
- YOLOv8m: batch=8 → 4
- 高分辨率: imgsz=800 → 640

### Q3: 如何选择最佳模型？

优先级：
1. **召回率最高** (如果漏检代价大)
2. **mAP50-95最高** (如果需要精确定位)
3. **F1-score最高** (平衡精确率和召回率)

### Q4: 训练太慢怎么办？

1. 减少epochs: 150 → 100
2. 只运行关键实验 (exp03, exp04, exp07, exp08)
3. 使用更快的GPU (V100, A100)

### Q5: 如何进一步提升性能？

1. **数据质量**: 检查标注准确性，增加困难样本
2. **模型集成**: 组合多个模型的预测结果
3. **后处理优化**: 调整NMS阈值、置信度阈值
4. **迁移学习**: 使用仓库场景预训练模型

---

## 下一步行动

### 1. 立即执行（今天）

```bash
# 启动批量训练
cd ~/forklift-training/cloud_training
nohup python run_experiments.py --data configs/forklift.yaml --output experiments > experiments.log 2>&1 &

# 监控进度
watch -n 60 "tail -20 experiments.log"
```

### 2. 等待完成（1-2天）

- 定期检查日志
- 监控GPU使用率和成本
- 如有异常及时中断

### 3. 分析结果（完成后）

```bash
# 查看对比报告
cat experiments/EXPERIMENT_REPORT.md

# 找出最佳模型
python -c "
import pandas as pd
df = pd.read_csv('experiments/comparison_report.csv')
best = df.loc[df['recall'].idxmax()]
print(f'最佳模型: {best[\"experiment_id\"]}')
print(f'召回率: {best[\"recall\"]:.4f}')
print(f'mAP50-95: {best[\"mAP50_95\"]:.4f}')
print(f'权重: {best[\"weights_path\"]}')
"
```

### 4. 部署最佳模型

```bash
# 下载最佳权重到本地
scp user@server:~/forklift-training/cloud_training/experiments/exp0X_xxx/weights/best.pt ./models/

# 更新部署配置
# 在 vision/configs/model_config.yaml 中指定新模型路径
```

---

## 技术细节

### 数据增强策略对比

| 增强方法 | 基线 | 强增强 | 效果 |
|----------|------|--------|------|
| Mosaic | 1.0 | 1.0 | 拼接4张图，增加小目标 |
| MixUp | 0.0 | 0.15 | 混合2张图，提升泛化 |
| CopyPaste | 0.0 | 0.1 | 复制粘贴目标，增加样本 |
| HSV变化 | 0.015/0.7/0.4 | 0.03/0.9/0.6 | 模拟光照变化 |
| 几何变换 | 小 | 大 | 模拟视角变化 |

### 损失函数权重调整

| 损失项 | 基线 | Focal Loss | Lower Conf |
|--------|------|------------|------------|
| box | 7.5 | 7.5 | 7.5 |
| cls | 0.5 | 1.0 ↑ | 0.3 ↓ |
| dfl | 1.5 | 1.5 | 1.5 |

- **cls↑**: 更关注分类，提升召回率
- **cls↓**: 降低分类要求，激进检测

### 模型参数量对比

| 模型 | 参数量 | FLOPs | 推理速度 (FPS) |
|------|--------|-------|----------------|
| YOLOv8n | 3.0M | 8.1G | 65+ |
| YOLOv8s | 11.1M | 28.4G | 45+ |
| YOLOv8m | 25.8M | 78.7G | 30+ |

---

## 联系支持

如有问题，请查看：
1. 训练日志: `experiments.log`
2. 错误信息: `experiments/experiment_results.json`
3. 项目文档: `../TRAINING_GUIDE.md`

**项目路径**: `.\cloud_training`

**最后更新**: 2026-03-04
