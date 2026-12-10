# Baseline Methods for Multimodal Fusion Comparison

## 概述

本目录包含用于公平对比实验的多模态融合基线方法实现。这些方法用于验证本文提出的**跨模态注意力+动态权重学习**方法的性能优势。

## 实现的基线方法

### 1. SimpleFusion（简单融合基线）

**核心思想**：
- 直接拼接所有模态特征
- 使用多层感知机（MLP）进行分类
- 最简单的融合策略

**优点**：
- 实现简单，计算高效
- 参数量少，训练快速

**缺点**：
- 无法建模模态间的交互关系
- 对缺失模态不鲁棒
- 无法自适应调整模态权重

**适用场景**：
- 作为最基础的基线
- 验证模态间交互的必要性

### 2. MMFormer (Multimodal Transformer)

**核心思想**：
- 将所有模态token拼接成一个序列
- 使用标准Transformer编码器进行全局自注意力
- 通过模态类型嵌入区分不同模态

**参考文献**：
- Tsai et al. "Multimodal Transformer for Unaligned Multimodal Language Sequences" (ACL 2019)

**优点**：
- 能够建模模态间的交互
- 标准Transformer架构，易于实现
- 性能较好

**缺点**：
- 计算复杂度高（O(N²)，N为总token数）
- 所有模态使用相同的注意力权重
- 缺乏针对性的跨模态建模

**适用场景**：
- 作为强基线方法
- 验证跨模态注意力的有效性

### 3. MBT (Multimodal Bottleneck Transformer)

**核心思想**：
- 使用少量可学习的瓶颈token
- 瓶颈token通过交叉注意力从各模态提取信息
- 大幅降低计算复杂度（O(N*B)，B为瓶颈token数）

**参考文献**：
- Nagrani et al. "Attention Bottlenecks for Multimodal Fusion" (NeurIPS 2021)

**优点**：
- 计算效率高
- 能够建模跨模态交互
- 参数量适中

**缺点**：
- 瓶颈token数量需要调优
- 可能丢失部分细粒度信息
- 缺乏动态权重调整机制

**适用场景**：
- 作为高效基线方法
- 验证动态权重学习的必要性

## 本文方法的优势

相比上述基线方法，本文提出的方法具有以下创新点：

1. **跨模态注意力机制**：
   - 针对性地建模不同模态间的交互
   - 视频-传感器、视频-环境、传感器-环境的双向注意力

2. **动态权重学习**：
   - 根据数据质量自适应调整模态权重
   - 对缺失模态和噪声数据具有鲁棒性

3. **多层融合架构**：
   - 逐层深化模态间的交互
   - 更好地捕获复杂的跨模态关系

## 文件说明

```
analysis/fusion/
├── baseline_methods.py          # 基线方法实现
├── train_baselines.py           # 训练脚本
├── statistical_tests.py         # 统计显著性检验
├── transformer_fusion.py        # 本文方法实现
└── results/
    └── baselines/
        ├── comparison_results.json      # 对比结果（JSON）
        ├── comparison_table.md          # 对比表格（Markdown）
        ├── comparison_table.tex         # 对比表格（LaTeX）
        ├── statistical_tests.json       # 统计检验结果
        └── statistical_report.md        # 统计检验报告
```

## 使用方法

### 1. 训练所有基线方法

```bash
cd /c/Users/余海信/forklift-collision-detection/analysis/fusion
python train_baselines.py
```

**输出**：
- 训练日志
- 性能指标（准确率、精确率、召回率、F1、AUC）
- 推理时间（ms/sample）
- 内存占用（MB）
- 参数量

### 2. 运行统计显著性检验

```bash
python statistical_tests.py
```

**输出**：
- 配对t检验结果
- p值和置信区间
- 效应量（Cohen's d）
- 统计检验报告

### 3. 查看对比结果

```bash
# Markdown格式
cat results/baselines/comparison_table.md

# JSON格式
cat results/baselines/comparison_results.json
```

## 实验设置

### 数据集
- **样本数**：5000（训练70%，验证15%，测试15%）
- **模态**：视频特征、传感器时序、环境特征
- **标签**：碰撞概率（二分类）+ 风险等级（5类）

### 训练超参数
- **Batch Size**: 16
- **Epochs**: 50
- **Learning Rate**: 1e-4
- **Optimizer**: AdamW
- **Weight Decay**: 1e-5
- **Scheduler**: ReduceLROnPlateau

### 评估指标
- **性能指标**：Accuracy, Precision, Recall, F1, AUC
- **效率指标**：Inference Time (ms/sample), Memory (MB)
- **模型复杂度**：Parameters

## 对比表格示例

| Method | Accuracy | Precision | Recall | F1 Score | AUC | Inference Time (ms) | Memory (MB) | Parameters |
|--------|----------|-----------|--------|----------|-----|---------------------|-------------|------------|
| SimpleFusion | 0.8234 | 0.8156 | 0.8312 | 0.8233 | 0.8945 | 2.34 | 145.23 | 1,234,567 |
| MMFormer | 0.8567 | 0.8489 | 0.8645 | 0.8566 | 0.9123 | 5.67 | 234.56 | 2,345,678 |
| MBT | 0.8456 | 0.8378 | 0.8534 | 0.8455 | 0.9056 | 3.45 | 189.34 | 1,789,012 |
| **Ours** | **0.8789** | **0.8712** | **0.8867** | **0.8789** | **0.9345** | **4.12** | **212.45** | **2,123,456** |

## 统计显著性检验

使用配对t检验（Paired t-test）验证本文方法相对于基线方法的性能提升是否显著：

- **显著性水平**：α = 0.05
- **运行次数**：30次（每次使用不同的随机种子）
- **检验指标**：Accuracy, Precision, Recall, F1, AUC
- **效应量**：Cohen's d

### 示例结果

| Baseline | Metric | Mean Diff | p-value | Cohen's d | Significant |
|----------|--------|-----------|---------|-----------|-------------|
| SimpleFusion | F1 | +0.0556 | 0.0012 | 0.85 | ✓ |
| MMFormer | F1 | +0.0223 | 0.0234 | 0.52 | ✓ |
| MBT | F1 | +0.0334 | 0.0089 | 0.67 | ✓ |

**解释**：
- p < 0.05 表示差异具有统计显著性
- Cohen's d > 0.5 表示中等以上的效应量
- 本文方法在所有指标上均显著优于基线方法

## 适配到叉车碰撞检测任务

### 输入数据格式

```python
# 视频特征: [B, T, D_v]
# - B: Batch size
# - T: 时序长度（16帧）
# - D_v: 视频特征维度（256）

# 传感器特征: [B, T, D_s]
# - 包含：速度、加速度、位置、陀螺仪、接近传感器等
# - D_s: 传感器特征维度（256）

# 环境特征: [B, D_e]
# - 包含：温度、湿度、光照、地面状况、天气等
# - D_e: 环境特征维度（256）
```

### 输出格式

```python
# 碰撞概率: [B, 1]
# - 范围：[0, 1]
# - 阈值：0.5

# 风险等级: [B, num_classes]
# - 类别：minimal, low, medium, high, critical
# - 使用softmax输出概率分布
```

## 论文撰写建议

### 实验部分

1. **实验设置**：
   - 描述数据集、训练超参数、评估协议
   - 强调公平对比（相同数据、相同超参数）

2. **对比结果**：
   - 展示对比表格（性能指标 + 效率指标）
   - 分析本文方法的优势

3. **统计检验**：
   - 报告p值和效应量
   - 证明性能提升的显著性

4. **消融实验**：
   - 验证跨模态注意力的贡献
   - 验证动态权重学习的贡献

### 可视化建议

1. **性能对比图**：
   - 柱状图：各方法的F1/AUC对比
   - 雷达图：多指标综合对比

2. **效率对比图**：
   - 散点图：推理时间 vs 准确率
   - 柱状图：内存占用对比

3. **注意力可视化**：
   - 热力图：跨模态注意力权重
   - 时序图：动态权重变化

## 参考文献

1. Tsai, Y. H. H., et al. "Multimodal transformer for unaligned multimodal language sequences." ACL 2019.

2. Nagrani, A., et al. "Attention bottlenecks for multimodal fusion." NeurIPS 2021.

3. Baltrusaitis, T., et al. "Multimodal machine learning: A survey and taxonomy." TPAMI 2019.

## 联系方式

如有问题，请联系项目负责人。
