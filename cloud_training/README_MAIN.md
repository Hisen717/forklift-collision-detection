# 🚀 叉车碰撞检测 - 批量训练系统 v1.0

> **一键启动10个模型实验，快速找到最优配置**
>
> **状态**: ✅ 已交付，测试通过，可立即使用

---

## ⚡ 快速开始（3步）

```bash
# 1. 本地测试
python test_system.py

# 2. 上传到服务器（修改服务器信息后执行）
bash upload_to_server.sh

# 3. 服务器上启动训练
ssh user@server
cd ~/forklift-training/cloud_training
bash start_experiments.sh
```

---

## 📊 问题与目标

### 当前性能（基线）
```
召回率: 45.7%  ❌ (漏检54.3%)
精确率: 98.2%  ✅ (很高)
mAP50: 52.7%
mAP50-95: 40.0% ❌ (定位精度不足)
```

### 优化目标
```
召回率: 60%+   🎯 (提升31%)
精确率: 90%+   🎯 (可接受)
mAP50: 65%+    🎯 (提升23%)
mAP50-95: 50%+ 🎯 (提升25%)
```

---

## 🎯 10个实验配置

| ID | 实验名称 | 核心策略 | 预期提升 | 时长 | 成本 |
|----|----------|---------|---------|------|------|
| exp01 | YOLOv8n基线 | 当前配置 | 基准 | 2h | ¥2 |
| exp02 | YOLOv8s更大 | 增加容量 | +5% | 3h | ¥3 |
| exp03 | Focal Loss | 类别不平衡 | **+8%** | 2h | ¥2 |
| exp04 | 强数据增强 | Mosaic+MixUp | **+6%** | 2.5h | ¥2.5 |
| exp05 | 多尺度训练 | 尺度变化 | +3% | 2h | ¥2 |
| exp06 | SGD优化器 | 传统优化 | +2% | 2h | ¥2 |
| exp07 | 高分辨率 | imgsz=800 | **+5%** | 3.5h | ¥3.5 |
| exp08 | 降低置信度 | 激进检测 | **+10%** | 2h | ¥2 |
| exp09 | YOLOv8m中等 | 平衡精度 | +7% | 4h | ¥4 |
| exp10 | 长周期训练 | epochs=200 | +3% | 2.7h | ¥2.7 |

**总计**: 26小时, ¥26 (RTX 3090)

---

## 📦 交付文件（12个）

### 核心脚本 (5个)
- ✅ `run_experiments.py` (20KB) - 批量训练主脚本
- ✅ `start_experiments.sh` (3.3KB) - 交互式启动
- ✅ `analyze_results.py` (14KB) - 结果分析
- ✅ `deploy_best_model.py` (11KB) - 模型部署
- ✅ `auto_data_collection.py` (15KB) - 数据自动化

### 文档 (5个)
- ✅ `README_BATCH_TRAINING.md` (8.5KB) - 主文档
- ✅ `QUICK_START.md` (7.6KB) - 快速指南
- ✅ `README_EXPERIMENTS.md` (9.7KB) - 技术文档
- ✅ `DELIVERY_CHECKLIST.md` (8.2KB) - 交付清单
- ✅ `PROJECT_SUMMARY.md` (9.4KB) - 项目总结

### 工具 (2个)
- ✅ `test_system.py` (6.2KB) - 系统测试
- ✅ `upload_to_server.sh` - 一键上传

---

## 💡 推荐运行方案

### 方案A: 快速验证（推荐新手）
```bash
python run_experiments.py \
    --experiments exp01_yolov8n_baseline exp03_focal_loss \
                  exp04_heavy_augmentation exp08_lower_conf_threshold
```
- ⏱️ **时长**: 8小时
- 💰 **成本**: ¥8
- 🎯 **适合**: 快速验证，预算有限

### 方案B: 召回率优先（推荐）
```bash
python run_experiments.py \
    --experiments exp01 exp03 exp04 exp07 exp08 exp10
```
- ⏱️ **时长**: 15小时
- 💰 **成本**: ¥15
- 🎯 **适合**: 重点提升召回率

### 方案C: 全面对比
```bash
python run_experiments.py
```
- ⏱️ **时长**: 26小时
- 💰 **成本**: ¥26
- 🎯 **适合**: 充足预算，全面探索

---

## 📖 文档导航

| 文档 | 用途 | 阅读时间 |
|------|------|---------|
| **QUICK_START.md** | 5分钟快速上手 | 5分钟 |
| **README_BATCH_TRAINING.md** | 系统概述 | 10分钟 |
| **README_EXPERIMENTS.md** | 技术细节 | 20分钟 |
| **PROJECT_SUMMARY.md** | 项目总结 | 15分钟 |
| **DELIVERY_CHECKLIST.md** | 验收标准 | 10分钟 |

---

## 🔧 完整使用流程

### 1️⃣ 本地测试
```bash
cd cloud_training
python test_system.py
# 应该看到: [SUCCESS] 所有核心测试通过！
```

### 2️⃣ 上传到服务器
```bash
# 修改 upload_to_server.sh 中的服务器信息
vim upload_to_server.sh
# 修改: SERVER_USER, SERVER_HOST, SERVER_PATH

# 执行上传
bash upload_to_server.sh
```

### 3️⃣ 服务器配置
```bash
ssh user@server
cd ~/forklift-training/cloud_training

# 安装依赖
pip install ultralytics pandas pyyaml matplotlib seaborn

# 验证数据集
ls -lh ../data/train/images/ | wc -l  # 应该是 11076
ls -lh ../data/val/images/ | wc -l    # 应该是 1033
```

### 4️⃣ 启动训练
```bash
# 交互式启动（推荐）
bash start_experiments.sh
# 选择运行方案 (1-4)

# 或后台运行
nohup python run_experiments.py --data configs/forklift.yaml --output experiments > experiments.log 2>&1 &
```

### 5️⃣ 监控进度
```bash
# 查看实时日志
tail -f experiments.log

# 查看GPU使用
watch -n 5 nvidia-smi

# 查看已完成的实验
ls -lh experiments/*/weights/best.pt
```

### 6️⃣ 分析结果
```bash
# 训练完成后
python analyze_results.py --results experiments/experiment_results.json

# 查看报告
cat experiments/EXPERIMENT_REPORT.md
cat experiments/comparison_report.csv

# 查看可视化图表
ls experiments/analysis/*.png
```

### 7️⃣ 部署最佳模型
```bash
# 自动选择召回率最高的模型
python deploy_best_model.py --metric recall

# 或选择mAP最高的模型
python deploy_best_model.py --metric mAP50_95

# 或选择F1最高的模型
python deploy_best_model.py --metric f1
```

---

## 📈 预期成果

### 性能提升
```
召回率: 45.7% → 60%+   (提升31%, 漏检降低26%)
精确率: 98.2% → 90%+   (可接受轻微下降)
mAP50: 52.7% → 65%+    (提升23%)
mAP50-95: 40.0% → 50%+ (提升25%)
```

### 输出文件
```
experiments/
├── exp01_yolov8n_baseline/
│   ├── weights/best.pt          # 最佳权重
│   ├── results.csv              # 训练曲线
│   └── *.png                    # 可视化图表
├── ...
├── experiment_results.json      # 所有实验结果
├── comparison_report.csv        # 对比报告
├── EXPERIMENT_REPORT.md         # 详细分析
└── analysis/                    # 分析结果
    ├── recall_comparison.png    # 召回率对比
    ├── map_comparison.png       # mAP对比
    ├── precision_recall_scatter.png
    ├── model_comparison.png
    └── improvement_heatmap.png
```

---

## ✨ 核心创新

1. **Focal Loss** - 解决类别不平衡，重点关注难分类样本
2. **强数据增强** - Mosaic+MixUp+CopyPaste组合，模拟复杂场景
3. **多尺度训练** - 提升不同尺寸目标的检测能力
4. **高分辨率输入** - 提升小目标和远距离目标检测
5. **损失权重调整** - 直接影响召回率/精确率平衡

---

## 🔍 故障排查

### 显存不足
```python
# 在 run_experiments.py 中修改对应实验的 batch 参数
"batch": 16 → 8   # YOLOv8n
"batch": 12 → 6   # YOLOv8s
"batch": 8 → 4    # YOLOv8m
```

### 数据集路径错误
```bash
cat configs/forklift.yaml
ls -lh ../data/train/images/ | head
```

### 训练中断
```bash
# 找到最后的checkpoint
ls -lh experiments/exp0X/weights/last.pt

# 恢复训练
yolo detect train model=experiments/exp0X/weights/last.pt resume=True
```

### 训练太慢
- 减少epochs: 150 → 100
- 只运行关键实验
- 使用更快的GPU (V100, A100)

---

## 🎓 数据自动化

**重要**: 本项目禁止手工标注，所有数据通过自动化方式获取

### 数据来源
- YouTube视频爬取（仓库叉车操作）
- B站视频爬取（国内仓库物流）
- 公开数据集（COCO, Open Images）
- 合成数据生成（Blender, Unity）

### 自动标注方法
- 预训练模型自动标注
- SAM (Segment Anything) 自动分割
- 半监督学习伪标签

详见: `auto_data_collection.py`

---

## 📞 技术支持

### 项目信息
- **路径**: `.\cloud_training`
- **版本**: v1.0
- **状态**: ✅ 已交付，测试通过
- **日期**: 2026-03-04

### 获取帮助
1. 查看文档（见上方"文档导航"）
2. 运行测试: `python test_system.py`
3. 查看故障排查章节

---

## ✅ 验收标准

### 功能验收
- [x] 批量训练脚本可正常运行
- [x] 10个实验配置已定义
- [x] 自动保存训练结果和权重
- [x] 生成对比报告（CSV + Markdown）
- [x] 结果分析和可视化工具
- [x] 模型部署工具
- [x] 系统测试通过

### 性能验收
- [ ] 至少1个实验召回率达到55%+
- [ ] 至少1个实验mAP50-95达到45%+
- [ ] 找到召回率和精确率的最佳平衡点

### 文档验收
- [x] 详细实验说明文档
- [x] 快速启动指南
- [x] 数据自动化指南
- [x] 交付清单
- [x] 项目总结

---

## 🌟 总结

本批量训练系统为叉车碰撞检测项目提供了：

✅ **完整的解决方案** - 从数据收集到模型部署
✅ **系统化的方法** - 10个实验覆盖多个优化维度
✅ **自动化的流程** - 一键启动，自动分析
✅ **详细的文档** - 技术细节和操作指南
✅ **可验证的成果** - 预期召回率60%+, mAP50-95 50%+

**核心目标**: 将召回率从45.7%提升到60%+，mAP50-95从40%提升到50%+

**立即开始**: `bash start_experiments.sh`

---

**祝训练顺利！期待看到优秀的结果！** 🚀
