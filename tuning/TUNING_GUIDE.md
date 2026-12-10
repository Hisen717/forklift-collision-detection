# YOLOv8 模型调参实验指南

## 📋 快速开始

### 1. 赋予脚本执行权限
```bash
chmod +x start_tuning_experiments.sh
```

### 2. 运行脚本
```bash
./start_tuning_experiments.sh
```

### 3. 选择运行模式
```
看到菜单后，输入：2
然后按 Enter
```

**就这样！** 脚本会自动处理一切。

---

## 📊 你会看到什么

### 开始时
```
==========================================
叉车碰撞检测 - 模型调参实验启动脚本
==========================================

检查依赖...
✓ 依赖检查完成

检查GPU...
✓ GPU: NVIDIA GeForce RTX 3090, 24.0GB

请选择运行模式:
1) 运行全部5个实验 (预计14小时)
2) 运行快速实验 (预计5小时)
...
```

### 训练中
```
进度: [1/2]

开始实验: exp04_yolov8s_upgrade
描述: 模型升级：YOLOv8s（从YOLOv8n升级，预期提升5-8%）

Epoch 1/200    GPU_mem 2.62G   box_loss 0.5233   cls_loss 0.6313
Epoch 2/200    GPU_mem 3.02G   box_loss 0.4523   cls_loss 0.4316
...
```

### 完成时
```
✓ 所有实验完成！

📊 实验结果汇总
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
实验名称 | mAP50 | mAP50-95 | 状态
exp04_yolov8s_upgrade | 0.75 | 0.51 | ✓
exp05_enhanced_augment | 0.76 | 0.53 | ✓
```

---

## ⏱️ 时间规划

| 选项 | 耗时 | 预期结果 | 推荐 |
|------|------|---------|------|
| 选项2（快速） | 5小时 | mAP50-95 ≈ 0.50-0.52 | ⭐ 第一次 |
| 选项1（完整） | 14小时 | mAP50-95 ≈ 0.55-0.60 | ⭐⭐⭐ 最佳 |

---

## 📈 预期改进

```
现在：
  mAP50-95: 0.451 ❌

运行快速实验后（5小时）：
  mAP50-95: 0.50-0.52 ✅ 提升 11-15%

运行完整实验后（14小时）：
  mAP50-95: 0.55-0.60 ✅ 提升 22-33%
```

---

## 🔬 五个调参阶段详解

### 阶段1️⃣：模型升级 (exp04_yolov8s_upgrade)
**目标**：从YOLOv8n升级到YOLOv8s
- **预期提升**：mAP50-95 ↑ 5-8%
- **关键改动**：
  - `model=yolov8s.pt` (参数量从3M增加到11M)
  - `batch=32` (增加batch size)
- **耗时**：~2.5小时
- **优先级**：⭐⭐⭐⭐⭐ 最关键

### 阶段2️⃣：数据增强优化 (exp05_enhanced_augment)
**目标**：增强数据增强策略
- **预期提升**：mAP50-95 ↑ 3-5%
- **关键改动**：
  - `degrees=10` (旋转增强)
  - `translate=0.2` (平移增强)
  - `scale=0.7` (缩放范围)
  - `shear=0.2` (剪切变换)
  - `mixup=0.1` (混合增强)
  - `copy_paste=0.1` (复制粘贴增强)
- **耗时**：~2.5小时
- **优先级**：⭐⭐⭐⭐

### 阶段3️⃣：损失函数调整 (exp06_loss_tuning)
**目标**：优化损失函数权重
- **预期提升**：mAP50-95 ↑ 2-4%
- **关键改动**：
  - `box=10.0` (定位损失权重，从7.5→10.0)
  - `cls=1.0` (分类损失权重)
  - `dfl=2.0` (分布焦点损失，从1.5→2.0)
- **耗时**：~2.5小时
- **优先级**：⭐⭐⭐⭐

### 阶段4️⃣：分辨率提升 (exp07_higher_resolution)
**目标**：增加输入分辨率以改进小目标检测
- **预期提升**：mAP50-95 ↑ 2-3%
- **关键改动**：
  - `imgsz=832` (从640提升到832)
  - `batch=24` (相应降低batch size以适应显存)
- **耗时**：~3.0小时
- **优先级**：⭐⭐⭐

### 阶段5️⃣：学习率优化 (exp08_lr_optimization)
**目标**：调整学习率策略
- **预期提升**：mAP50-95 ↑ 1-2%
- **关键改动**：
  - `lr0=0.002` (初始学习率提升)
  - `lrf=0.001` (最终学习率降低)
  - `warmup_epochs=5.0` (增加预热轮数)
  - `close_mosaic=15` (延迟关闭mosaic)
  - `epochs=250` (增加训练轮数)
- **耗时**：~3.5小时
- **优先级**：⭐⭐⭐

---

## 📊 预期结果对比

| 指标 | 基线 | 目标 | 提升幅度 |
|------|------|------|---------|
| **mAP50-95** | 0.451 | 0.50-0.58 | ↑ 10-30% |
| **mAP50** | 0.722 | 0.75-0.80 | ↑ 3-10% |
| **Recall** | 0.72 | >0.70 | ✓ 已达成 |

### 累积提升预测
```
基线 (exp01_yolov8n_baseline):
  mAP50-95: 0.451

↓ +exp04 (模型升级)
  mAP50-95: 0.451 + 0.05 = 0.501

↓ +exp05 (数据增强)
  mAP50-95: 0.501 + 0.04 = 0.541

↓ +exp06 (损失函数)
  mAP50-95: 0.541 + 0.03 = 0.571

↓ +exp07 (分辨率)
  mAP50-95: 0.571 + 0.02 = 0.591 ✓ 超目标

↓ +exp08 (学习率)
  mAP50-95: 0.591 + 0.01 = 0.601 ✓ 超目标
```

---

## 🚀 推荐执行计划

### 方案A：完整优化（推荐）
```bash
# 选择选项 1：运行全部5个实验
# 总耗时：~14小时
# 预期最终结果：mAP50-95 ≈ 0.55-0.60, mAP50 ≈ 0.78-0.82
```

### 方案B：快速验证
```bash
# 选择选项 2：快速实验（exp04+exp05）
# 总耗时：~5小时
# 预期结果：mAP50-95 ≈ 0.50-0.52, mAP50 ≈ 0.75-0.77
```

### 方案C：关键优化
```bash
# 选择选项 3：关键实验（exp04+exp06）
# 总耗时：~5小时
# 预期结果：mAP50-95 ≈ 0.51-0.53, mAP50 ≈ 0.76-0.78
```

---

## 📁 输出文件结构

```
experiments/
├── exp04_yolov8s_upgrade/
│   ├── weights/
│   │   ├── best.pt          ← 最佳模型
│   │   └── last.pt
│   ├── results.csv          ← 训练结果
│   ├── confusion_matrix.png
│   └── ...
├── exp05_enhanced_augment/
│   └── ...
├── exp06_loss_tuning/
│   └── ...
├── exp07_higher_resolution/
│   └── ...
└── exp08_lr_optimization/
    └── ...
```

---

## 📈 查看训练过程

### 实时监控（训练中）
```bash
# 在另一个终端运行
tensorboard --logdir experiments
# 然后访问 http://localhost:6006
```

### 查看最终结果
```bash
# 查看特定实验的结果
cat experiments/exp04_yolov8s_upgrade/results.csv

# 查看混淆矩阵
open experiments/exp04_yolov8s_upgrade/confusion_matrix.png

# 查看训练曲线
open experiments/exp04_yolov8s_upgrade/results.png
```

---

## 🔍 模型评估

### 验证最佳模型
```bash
# 使用最佳模型进行验证
yolo detect val model=experiments/exp08_lr_optimization/weights/best.pt \
  data=configs/forklift.yaml \
  imgsz=832 \
  batch=32 \
  device=0
```

### 推理测试
```bash
# 在测试图像上运行推理
yolo detect predict model=experiments/exp08_lr_optimization/weights/best.pt \
  source=test_images/ \
  imgsz=832 \
  conf=0.25 \
  device=0
```

---

## ⚙️ 常见问题

### Q1: 显存不足怎么办？
**A**: 降低batch size
```bash
# 在脚本中修改对应实验的 batch 参数
batch=16  # 从32降低到16
```

### Q2: 训练中断了怎么办？
**A**: 脚本支持断点续训
```bash
# 重新运行脚本，选择同一个实验
# YOLO会自动检测并继续训练
```

### Q3: 如何只运行某个实验？
**A**: 选择选项5（自定义选择）
```bash
# 脚本会列出所有实验，输入对应编号即可
```

### Q4: 如何修改某个实验的参数？
**A**: 编辑脚本中的EXPERIMENTS数组
```bash
# 编辑 start_tuning_experiments.sh
# 找到对应实验的配置，修改参数即可
```

### Q5: 预期结果没有达到怎么办？
**A**: 尝试以下方案
1. 增加训练轮数：`epochs=300`
2. 使用更大的模型：`model=yolov8m.pt`
3. 增加数据增强强度
4. 调整学习率：`lr0=0.0015`

---

## 💡 性能优化建议

### 如果mAP50-95仍未达到目标
```bash
# 1. 尝试YOLOv8m模型
model=yolov8m.pt
batch=16  # 相应降低batch size

# 2. 增加训练轮数
epochs=300
patience=70

# 3. 增强数据增强
mixup=0.2
copy_paste=0.2
```

### 如果Recall不足
```bash
# 1. 增加分类损失权重
cls=1.5

# 2. 降低置信度阈值
conf=0.25

# 3. 增加NMS IoU阈值
iou=0.6
```

### 如果推理速度太慢
```bash
# 1. 使用更小的模型
model=yolov8n.pt

# 2. 降低输入分辨率
imgsz=640

# 3. 使用模型量化
int8=True
```

---

## 📝 脚本功能说明

### 自动检查
- ✓ Python和ultralytics依赖
- ✓ 数据集配置文件
- ✓ GPU可用性和显存

### 自动生成
- ✓ 实验配置展示
- ✓ YOLO命令构建
- ✓ 结果汇总报告
- ✓ 训练时间统计

### 用户交互
- ✓ 菜单选择系统
- ✓ 自定义实验组合
- ✓ 配置预览功能
- ✓ 进度显示

---

## 🎯 下一步行动

### 立即开始
```bash
cd ./cloud_training
chmod +x start_tuning_experiments.sh
./start_tuning_experiments.sh
# 选择选项 1（推荐）或 2（快速验证）
```

### 监控进度
```bash
# 在另一个终端
tensorboard --logdir experiments
```

### 完成后分析
```bash
# 查看最佳模型性能
cat experiments/exp08_lr_optimization/results.csv | tail -5
```

---

## 📞 技术支持

如有问题，请检查：
1. GPU是否可用：`nvidia-smi`
2. 数据集是否完整：`ls -la data/`
3. 配置文件是否正确：`cat configs/forklift.yaml`
4. 磁盘空间是否充足：`df -h`

---

**祝你调参顺利！🚀**
