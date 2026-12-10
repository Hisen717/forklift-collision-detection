# 批量训练实验 - 快速启动指南

## 🚀 一键启动

### 在云GPU服务器上执行

```bash
# 1. 上传代码到服务器
cd ~/forklift-training/cloud_training

# 2. 确保数据集已准备好ls -lh ../data/train/images/ | wc -l  # 应该显示11076
ls -lh ../data/val/images/ | wc -l    # 应该显示1033


# 3. 启动批量训练（推荐使用nohup后台运行）
nohup python run_experiments.py --data configs/forklift.yaml --output experiments > experiments.log 2>&1 &

# 4. 查看实时日志
tail -f experiments.log

# 5. 查看进度（另开终端）
watch -n 60 "tail -20 experiments.log"
```

---

## 📊 实验配置总览

| ID | 实验名称 | 核心策略 | 预期召回率提升 | 预期mAP提升 | 训练时长 | 成本 |
|----|----------|----------|----------------|-------------|----------|------|
| exp01 | YOLOv8n基线 | 当前配置 | 基准(45.7%) | 基准(40.0%) | 2.0h | ¥2.0 |
| exp02 | YOLOv8s更大模型 | 增加模型容量 | +5% | +3% | 3.0h | ¥3.0 |
| exp03 | Focal Loss | 类别不平衡 | +8% | +2% | 2.0h | ¥2.0 |
| exp04 | 强数据增强 | Mosaic+MixUp | +6% | +4% | 2.5h | ¥2.5 |
| exp05 | 多尺度训练 | 尺度变化 | +3% | +3% | 2.0h | ¥2.0 |
| exp06 | SGD优化器 | 传统优化器 | +2% | +1% | 2.0h | ¥2.0 |
| exp07 | 高分辨率 | imgsz=800 | +4% | +5% | 3.5h | ¥3.5 |
| exp08 | 降低置信度 | 激进检测 | +10% | +1% | 2.0h | ¥2.0 |
| exp09 | YOLOv8m中等 | 平衡精度速度 | +7% | +6% | 4.0h | ¥4.0 |
| exp10 | 长周期训练 | epochs=200 | +3% | +2% | 2.7h | ¥2.7 |
| **总计** | - | - | - | - | **~26h** | **¥26** |

---

## 🎯 推荐运行方案

### 方案A: 快速验证（4个实验，8小时，¥8）

**适合**: 预算有限，快速找到改进方向

```bash
python run_experiments.py \
    --data configs/forklift.yaml \
    --output experiments \
    --experiments \
        exp01_yolov8n_baseline \
        exp03_focal_loss \
        exp04_heavy_augmentation \
        exp08_lower_conf_threshold
```

**预期最佳结果**: 召回率55%+, mAP50-95 43%+

---

### 方案B: 全面对比（10个实验，26小时，¥26）

**适合**: 充足预算，全面探索最优配置

```bash
python run_experiments.py \
    --data configs/forklift.yaml \
    --output experiments
```

**预期最佳结果**: 召回率60%+, mAP50-95 46%+

---

### 方案C: 召回率优先（6个实验，15小时，¥15）

**适合**: 重点提升召回率，减少漏检

```bash
python run_experiments.py \
    --data configs/forklift.yaml \
    --output experiments \
    --experiments \
        exp01_yolov8n_baseline \
        exp03_focal_loss \
        exp04_heavy_augmentation \
        exp07_high_resolution \
        exp08_lower_conf_threshold \
        exp10_long_training
```

**预期最佳结果**: 召回率58%+, mAP50-95 44%+

---

## 📈 结果查看

### 训练完成后

```bash
# 1. 查看Markdown报告（最详细）
cat experiments/EXPERIMENT_REPORT.md

# 2. 查看CSV对比表
cat experiments/comparison_report.csv

# 3. 查看JSON原始数据
cat experiments/experiment_results.json

# 4. 找出最佳模型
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

### 实时监控

```bash
# 查看当前训练进度
tail -100 experiments.log | grep "Epoch"

# 查看GPU使用情况
watch -n 5 nvidia-smi

# 查看已完成的实验
ls -lh experiments/*/weights/best.pt
```

---

## 🔧 故障排查

### 问题1: 显存不足 (CUDA out of memory)

**解决方案**: 减小batch size

```python
# 在 run_experiments.py 中修改对应实验的 batch 参数
"batch": 16  →  "batch": 8   # YOLOv8n
"batch": 12  →  "batch": 6   # YOLOv8s
"batch": 8   →  "batch": 4   # YOLOv8m
```

### 问题2: 数据集路径错误

**解决方案**: 检查配置文件

```bash
# 查看数据集配置
cat configs/forklift.yaml

# 验证路径存在
ls -lh ../data/train/images/ | head
ls -lh ../data/val/images/ | head
```

### 问题3: 训练中断

**解决方案**: 使用断点续训

```bash
# 找到最后的checkpoint
ls -lh experiments/exp0X_xxx/weights/last.pt

# 手动恢复训练
yolo detect train \
    data=configs/forklift.yaml \
    model=experiments/exp0X_xxx/weights/last.pt \
    resume=True
```

### 问题4: 训练太慢

**解决方案**:
1. 减少epochs: 150 → 100
2. 使用更快的GPU (V100, A100)
3. 只运行关键实验

---

## 📦 输出文件说明

```
experiments/
├── exp01_yolov8n_baseline/
│   ├── weights/
│   │   ├── best.pt              # 最佳权重（mAP最高）
│   │   └── last.pt              # 最后权重（用于续训）
│   ├── results.csv              # 训练曲线数据
│   ├── results.png              # 训练曲线图
│   ├── confusion_matrix.png     # 混淆矩阵
│   ├── F1_curve.png             # F1曲线
│   ├── PR_curve.png             # PR曲线
│   └── labels.jpg               # 标签分布
├── exp02_yolov8s_larger/
│   └── ...
├── ...
├── experiment_results.json      # 所有实验结果（JSON格式）
├── comparison_report.csv        # 对比报告（CSV格式）
└── EXPERIMENT_REPORT.md         # 详细分析报告（Markdown）
```

---

## 🎓 关键指标解读

### 召回率 (Recall)
- **定义**: 所有真实碰撞中，被检测出的比例
- **当前**: 45.7% (漏检54.3%)
- **目标**: 60%+ (漏检<40%)
- **重要性**: ⭐⭐⭐⭐⭐ (漏检代价大)

### 精确率 (Precision)
- **定义**: 所有检测结果中，真正是碰撞的比例
- **当前**: 98.2% (误报1.8%)
- **目标**: 90%+ (可接受10%误报)
- **重要性**: ⭐⭐⭐ (误报代价小)

### mAP50
- **定义**: IoU阈值0.5时的平均精度
- **当前**: 52.7%
- **目标**: 65%+
- **重要性**: ⭐⭐⭐⭐

### mAP50-95
- **定义**: IoU阈值0.5-0.95的平均精度
- **当前**: 40.0%
- **目标**: 50%+
- **重要性**: ⭐⭐⭐⭐⭐ (反映定位精度)

---

## 🚀 下一步行动

### 立即执行（今天）

1. **上传代码到云服务器**
```bash
# 本地执行
scp -r cloud_training/ user@server:~/forklift-training/
```

2. **启动批量训练**
```bash
# 服务器执行
cd ~/forklift-training/cloud_training
nohup python run_experiments.py --data configs/forklift.yaml --output experiments > experiments.log 2>&1 &
```

3. **监控进度**
```bash
# 每小时检查一次
tail -f experiments.log
```

### 等待完成（1-2天）

- 定期检查日志
- 监控GPU使用率
- 关注成本消耗

### 分析结果（完成后）

1. 查看对比报告
2. 选择最佳模型
3. 下载权重到本地
4. 更新部署配置

### 部署验证（1周内）

1. 在测试集上验证
2. 在真实场景中测试
3. 收集用户反馈
4. 持续优化迭代

---

## 📞 技术支持

**项目路径**: `.\cloud_training`

**相关文档**:
- 详细实验说明: `README_EXPERIMENTS.md`
- 数据收集指南: `auto_data_collection.py`
- 训练脚本: `run_experiments.py`
- 启动脚本: `start_experiments.sh`

**常见问题**: 参见 `README_EXPERIMENTS.md` 的"常见问题"章节

---

**最后更新**: 2026-03-04
**版本**: v1.0
