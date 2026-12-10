# 碰撞原因分类器模块

## 概述

本模块实现了24类细粒度碰撞原因分类器，支持多标签分类、层次化分类和模型集成。

## 功能特性

### 1. 层次化分类器 (`hierarchical_classifier.py`)
- 先分8大类，再分24子类
- 层次化损失函数联合优化
- 支持Top-K预测

### 2. 多标签分类器 (`multi_label_classifier.py`)
- 一次碰撞可预测多个原因
- 注意力机制增强特征
- 基于严重程度的加权预测

### 3. 集成分类器 (`ensemble_classifier.py`)
- 多模型投票机制
- 支持加权平均、Stacking等策略
- 不确定性估计和模型一致性分析

### 4. 损失函数 (`losses.py`)
- **Focal Loss**: 处理类别不平衡
- **层次化Focal Loss**: 联合优化主类别和子类别
- **标签平滑**: 防止过度自信
- **一致性损失**: 确保层次化和全局预测一致

### 5. 置信度校准 (`calibration.py`)
- **Temperature Scaling**: 校准模型输出概率
- **ECE/MCE指标**: 评估校准质量
- 支持单标签和多标签校准

### 6. 训练器 (`trainer.py`)
- 完整的训练流程
- 早停和学习率调度
- 自动模型保存和历史记录

### 7. 推理引擎 (`inference.py`)
- 快速批量推理
- Top-K预测和置信度过滤
- 风险评估和文字解释生成

### 8. 混淆矩阵分析 (`confusion_matrix.py`)
- 混淆矩阵可视化
- 错误模式分析
- 每类别性能指标
- 主类别级别分析

## 使用示例

### 训练模型

```python
from classifier import HierarchicalCollisionClassifier, ClassifierTrainer
from classifier.losses import CombinedLoss
import torch.optim as optim

# 创建模型
model = HierarchicalCollisionClassifier(
    input_dim=512,
    hidden_dim=256,
    num_categories=8,
    num_subcategories=24
)

# 创建损失函数
criterion = CombinedLoss(
    use_focal=True,
    use_hierarchical=True,
    focal_gamma=2.0
)

# 创建优化器
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

# 训练
trainer = ClassifierTrainer(model, criterion, optimizer)
trainer.fit(train_loader, val_loader, num_epochs=50)
```

### 推理

```python
from classifier import CollisionClassifierInference

# 创建推理引擎
inference = CollisionClassifierInference(model, device='cuda')

# 预测
results = inference.predict(features, top_k=3)

# 打印解释
for result in results:
    print(inference.explain_prediction(result))

    # 风险评估
    risk = inference.get_risk_assessment(result)
    print(f"风险等级: {risk['risk_level']}")
```

### 集成模型

```python
from classifier import EnsembleCollisionClassifier

# 创建多个模型
models = [model1, model2, model3]

# 创建集成
ensemble = EnsembleCollisionClassifier(
    models=models,
    weights=[0.4, 0.35, 0.25],
    ensemble_method='weighted_average'
)

# 预测（带不确定性）
indices, probs, uncertainty = ensemble.predict_top_k(
    features, k=3, return_uncertainty=True
)
```

### 评估和分析

```python
from classifier.confusion_matrix import ConfusionMatrixAnalyzer

# 创建分析器
analyzer = ConfusionMatrixAnalyzer()

# 计算混淆矩阵
cm = analyzer.compute_confusion_matrix(y_true, y_pred, normalize='true')

# 绘制
analyzer.plot_confusion_matrix(cm, save_path='confusion_matrix.png')

# 错误分析
errors = analyzer.analyze_errors(y_true, y_pred, top_k=10)
print(f"最常见错误: {errors['top_errors']}")

# 分类报告
report = analyzer.generate_classification_report(y_true, y_pred)
print(report)
```

## 技术创新

### 1. 层次化损失函数
联合优化主类别和子类别，利用分类体系的层次结构：

```
L_total = α * L_category + β * L_subcategory + γ * L_consistency
```

### 2. 类别加��策略
根据碰撞严重程度动态加权：

```python
weight_i = severity_weight_i * (1 + log(frequency_i))
```

### 3. 置信度校准
使用Temperature Scaling校准输出概率：

```
P_calibrated = softmax(logits / T)
```

### 4. 集成多样性
通过余弦距离衡量模型多样性，确保集成效果。

## 模型架构

### 层次化分类器

```
Input (512)
  ↓
Shared Encoder (512 → 256)
  ↓
  ├─→ Category Head (256 → 8)
  │
  └─→ Subcategory Heads (256 → 24)
       ├─→ Visibility (3 classes)
       ├─→ Speed (3 classes)
       ├─→ Pedestrian (2 classes)
       └─→ ... (8 branches)
```

### 多标签分类器

```
Input (512)
  ↓
Feature Extractor (512 → 256 → 128)
  ↓
Attention Mechanism
  ↓
Classifier (128 → 24)
  ↓
Sigmoid (Multi-label output)
```

## 性能指标

- **Macro F1**: 宏平均F1分数
- **Micro F1**: 微平均F1分数
- **Hamming Loss**: 多标签汉明损失
- **ECE**: 期望校准误差
- **Top-K Accuracy**: Top-K准确率

## 文件结构

```
classifier/
├── __init__.py                    # 模块初始化
├── hierarchical_classifier.py     # 层次化分类器
├── multi_label_classifier.py      # 多标签分类器
├── ensemble_classifier.py         # 集成分类器
├── losses.py                      # 损失函数
├── calibration.py                 # 置信度校准
├── trainer.py                     # 训练器
├── inference.py                   # 推理引擎
├── confusion_matrix.py            # 混淆矩阵分析
├── train_example.py               # 训练示例
└── README.md                      # 本文档
```

## 依赖项

```
torch >= 2.0.0
numpy >= 1.24.0
scikit-learn >= 1.3.0
matplotlib >= 3.7.0
seaborn >= 0.12.0
tqdm >= 4.65.0
```

## 未来改进

1. **自适应权重学习**: 自动学习类别权重而非手动设置
2. **对比学习**: 使用对比损失增强特征区分度
3. **知识蒸馏**: 从大模型蒸馏到小模型
4. **主动学习**: 选择最有价值的样本进行标注
5. **零样本学习**: 处理未见过的碰撞类型

## 引用

如果使用本模块，请引用：

```
@software{collision_classifier_2026,
  title={Forklift Collision Cause Classifier},
  author={Your Team},
  year={2026},
  url={https://github.com/your-repo}
}
```

## 许可证

MIT License

## 联系方式

如有问题或建议，请联系开发团队。
