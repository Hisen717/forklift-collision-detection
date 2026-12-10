# 叉车碰撞检测系统 - 批量训练与模型优化

## 🎯 项目概述

本批量训练系统为叉车碰撞检测项目设计，旨在通过**10个不同的模型配置横向对比**，快速找到最优配置，提升系统的召回率和定位精度。

### 当前性能问题
- ✅ 精确率: 98.2% (很高)
- ❌ 召回率: 45.7% (偏低，漏检54.3%)
- ❌ mAP50-95: 40.0% (定位精度不足)

### 优化目标
- 🎯 召回率: 60%+ (提升31%)
- 🎯 mAP50-95: 50%+ (提升25%)
- 🎯 保持精确率: 90%+

---

## 📦 系统组成

### 核心脚本
1. **run_experiments.py** - 批量训练主脚本
   - 10个预定义实验配置
   - 自动训练、评估、保存结果
   - 生成对比报告

2. **start_experiments.sh** - 交互式启动脚本
   - 4种运行方案可选
   - 自动检查环境和依赖
   - 友好的用户界面

3. **analyze_results.py** - 结果分析工具
   - 生成5张可视化图表
   - 自动找出最佳配置
   - 生成详细分析报告

4. **deploy_best_model.py** - 模型部署工具
   - 自动选择最佳模型
   - 更新项目配置
   - 生成部署报告

5. **auto_data_collection.py** - 数据自动化指南
   - YouTube/B站视频爬取
   - 公开数据集下载
   - 自动标注方案

### 文档
- **QUICK_START.md** - 快速启动指南（5分钟上手）
- **README_EXPERIMENTS.md** - 详细技术文档
- **DELIVERY_CHECKLIST.md** - 完整交付清单

---

## 🚀 快速开始

### 1. 上传到云服务器

```bash
# 本地执行
cd .
scp -r cloud_training/ user@server:~/forklift-training/
```

### 2. 启动训练

```bash
# 服务器执行
cd ~/forklift-training/cloud_training

# 方式A: 交互式启动（推荐）
bash start_experiments.sh

# 方式B: 直接运行全部实验
nohup python run_experiments.py --data configs/forklift.yaml --output experiments > experiments.log 2>&1 &

# 方式C: 只运行关键实验（快速验证）
python run_experiments.py \
    --data configs/forklift.yaml \
    --output experiments \
    --experiments exp03_focal_loss exp04_heavy_augmentation exp08_lower_conf_threshold
```

### 3. 监控进度

```bash
# 查看实时日志
tail -f experiments.log

# 查看GPU使用
watch -n 5 nvidia-smi
```

### 4. 分析结果

```bash
# 训练完成后
python analyze_results.py --results experiments/experiment_results.json

# 查看报告
cat experiments/EXPERIMENT_REPORT.md
```

### 5. 部署最佳模型

```bash
# 自动选择并部署召回率最高的模型
python deploy_best_model.py --metric recall

# 或选择mAP最高的模型
python deploy_best_model.py --metric mAP50_95
```

---

## 🔬 10个实验配置

| ID | 名称 | 核心策略 | 预期召回率提升 | 预期mAP提升 | 时长 | 成本 |
|----|------|---------|---------------|------------|------|------|
| exp01 | YOLOv8n基线 | 当前配置 | 基准 | 基准 | 2.0h | ¥2 |
| exp02 | YOLOv8s更大 | 增加容量 | +5% | +3% | 3.0h | ¥3 |
| exp03 | Focal Loss | 类别不平衡 | **+8%** | +2% | 2.0h | ¥2 |
| exp04 | 强数据增强 | Mosaic+MixUp | **+6%** | +4% | 2.5h | ¥2.5 |
| exp05 | 多尺度训练 | 尺度变化 | +3% | +3% | 2.0h | ¥2 |
| exp06 | SGD优化器 | 传统优化 | +2% | +1% | 2.0h | ¥2 |
| exp07 | 高分辨率 | imgsz=800 | +4% | **+5%** | 3.5h | ¥3.5 |
| exp08 | 降低置信度 | 激进检测 | **+10%** | +1% | 2.0h | ¥2 |
| exp09 | YOLOv8m中等 | 平衡精度 | +7% | +6% | 4.0h | ¥4 |
| exp10 | 长周期训练 | epochs=200 | +3% | +2% | 2.7h | ¥2.7 |

**总计**: 26小时, ¥26 (RTX 3090)

---

## 💡 关键创新点

### 1. 算法层面
- **Focal Loss**: 解决类别不平衡，重点关注难分类样本
- **强数据增强**: Mosaic+MixUp+CopyPaste组合
- **多尺度训练**: 提升不同尺寸目标检测
- **高分辨率输入**: 提升小目标检测

### 2. 训练策略
- **损失权重调整**: 直接影响召回率/精确率平衡
- **优化器对比**: AdamW vs SGD
- **长周期训练**: 充分挖掘模型潜力

### 3. 模型架构
- **多模型对比**: YOLOv8n/s/m
- **参数量 vs 性能**: 分析计算成本和精度权衡

---

## 📊 输出结果

### 文件结构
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

### 关键报告
1. **experiment_results.json** - 原始数据（JSON）
2. **comparison_report.csv** - 对比表格（Excel可打开）
3. **EXPERIMENT_REPORT.md** - 详细分析报告
4. **analysis/*.png** - 5张可视化图表

---

## 💰 运行方案

### 方案A: 快速验证（推荐新手）
- **实验数**: 4个
- **时长**: 8小时
- **成本**: ¥8
- **实验**: exp01, exp03, exp04, exp08

### 方案B: 召回率优先（推荐）
- **实验数**: 6个
- **时长**: 15小时
- **成本**: ¥15
- **实验**: exp01, exp03, exp04, exp07, exp08, exp10

### 方案C: 全面对比
- **实验数**: 10个
- **时长**: 26小时
- **成本**: ¥26
- **实验**: 全部

---

## 🔧 故障排查

### 显存不足
```python
# 减小batch size
"batch": 16 → 8  # YOLOv8n
"batch": 12 → 6  # YOLOv8s
"batch": 8 → 4   # YOLOv8m
```

### 数据集路径错误
```bash
# 检查配置
cat configs/forklift.yaml

# 验证数据存在
ls -lh ../data/train/images/ | wc -l
```

### 训练中断
```bash
# 恢复训练
yolo detect train \
    model=experiments/exp0X/weights/last.pt \
    resume=True
```

---

## 📈 预期成果

### 性能提升
- 召回率: 45.7% → **60%+** (提升31%)
- mAP50-95: 40.0% → **50%+** (提升25%)
- 漏检率: 54.3% → **<40%** (降低26%)

### 实际价值
1. **减少碰撞漏检**: 从54%降低到40%以下
2. **提升定位精度**: 检测框更准确
3. **增强鲁棒性**: 复杂场景表现更好

---

## 📞 技术支持

### 文档导航
- 快速上手: `QUICK_START.md`
- 技术细节: `README_EXPERIMENTS.md`
- 交付清单: `DELIVERY_CHECKLIST.md`

### 项目路径
```
.\cloud_training
```

### 下一步行动
1. ✅ 上传代码到云服务器
2. ✅ 启动批量训练
3. ⏳ 等待完成（1-2天）
4. ⏳ 分析结果，选择最佳模型
5. ⏳ 部署验证，持续优化

---

## 🎓 数据自动化

**重要**: 本项目禁止手工标注，所有数据通过自动化方式获取。

### 数据来源
1. **YouTube视频**: 仓库叉车操作视频
2. **B站视频**: 国内仓库物流视频
3. **公开数据集**: COCO, Open Images
4. **合成数据**: Blender, Unity生成

### 自动标注方法
1. **预训练模型**: 使用YOLOv8预标注
2. **SAM模型**: Segment Anything自动分割
3. **半监督学习**: 伪标签迭代训练

详见: `auto_data_collection.py`

---

## ✅ 验收标准

### 功能
- [x] 批量训练脚本可运行
- [x] 10个实验配置已定义
- [x] 自动保存结果和权重
- [x] 生成对比报告
- [x] 结果分析工具

### 性能
- [ ] 至少1个实验召回率达到55%+
- [ ] 至少1个实验mAP50-95达到45%+
- [ ] 找到最佳平衡点

### 文档
- [x] 详细技术文档
- [x] 快速启动指南
- [x] 数据自动化指南
- [x] 交付清单

---

**版本**: v1.0
**状态**: ✅ 已交付，可立即使用
**最后更新**: 2026-03-04

---

## 🌟 总结

本批量训练系统为叉车碰撞检测项目提供了：

✅ **10个精心设计的实验配置**，覆盖多个优化维度
✅ **全自动化训练流程**，一键启动，自动保存
✅ **完整的分析工具**，快速找到最优配置
✅ **详细的文档**，包含技术细节和操作指南
✅ **数据自动化方案**，无需手工标注

**核心目标**: 召回率从45.7%提升到60%+，mAP50-95从40%提升到50%+

**立即开始**: `bash start_experiments.sh`
