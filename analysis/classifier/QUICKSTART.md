# 碰撞原因分类器 - 快速开始指南

## 安装

```bash
# 安装依赖
pip install torch torchvision numpy scikit-learn matplotlib seaborn tqdm

# 或使用requirements.txt
pip install -r requirements.txt
```

## 快速开始

### 1. 训练模型

```python
import torch
from torch.utils.data import DataLoader
from classifier import HierarchicalCollisionClassifier, ClassifierTrainer
from classifier.losses import CombinedLoss
from classifier.config import MODEL_CONFIG, TRAINING_CONFIG, LOSS_CONFIG

# 准备数据
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# 创建模型
model = HierarchicalCollisionClassifier(**MODEL_CONFIG['hierarchical'])

# 创建损失函数
criterion = CombinedLoss(**LOSS_CONFIG)

# 创建优化器
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=TRAINING_CONFIG['learning_rate'],
    weight_decay=TRAINING_CONFIG['weight_decay']
)

# 训练
trainer = ClassifierTrainer(model, criterion, optimizer, device='cuda')
trainer.fit(
    train_loader,
    val_loader,
    num_epochs=TRAINING_CONFIG['num_epochs'],
    early_stopping_patience=TRAINING_CONFIG['early_stopping_patience']
)
```

### 2. 推理

```python
from classifier import CollisionClassifierInference

# 加载模型
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# 创建推理引擎
inference = CollisionClassifierInference(model, device='cuda')

# 预测
features = torch.randn(1, 512)  # 替换为实际特征
results = inference.predict(features, top_k=3)

# 查看结果
for result in results:
    print(inference.explain_prediction(result))
```

### 3. 评估

```python
from classifier.confusion_matrix import ConfusionMatrixAnalyzer

# 收集预测
y_true, y_pred = [], []
for batch in val_loader:
    outputs = model(batch['features'])
    preds = torch.argmax(outputs['global_subcat_probs'], dim=-1)
    y_pred.extend(preds.cpu().numpy())
    y_true.extend(torch.argmax(batch['subcategory'], dim=-1).numpy())

# 分析
analyzer = ConfusionMatrixAnalyzer()
cm = analyzer.compute_confusion_matrix(y_true, y_pred, normalize='true')
analyzer.plot_confusion_matrix(cm, save_path='confusion_matrix.png')

# 错误分析
errors = analyzer.analyze_errors(y_true, y_pred, top_k=10)
print(f"Top 10 errors: {errors['top_errors']}")
```

## 24类碰撞原因

### 8大类别
1. **visibility** - 视野/盲区问题
2. **speed** - 速度相关
3. **pedestrian** - 行人相关
4. **cargo** - 货物相关
5. **environment** - 环境因素
6. **operator** - 操作员因素
7. **equipment** - 设备故障
8. **procedure** - 流程违规

### 24子类别

#### 视野/盲区 (3)
- VIS001: 后方盲区
- VIS002: 货叉遮挡视线
- VIS003: 转角盲区

#### 速度相关 (3)
- SPD001: 超速行驶
- SPD002: 刹车不及时
- SPD003: 转弯速度过快

#### 行人相关 (2)
- PED001: 行人违规穿行
- PED002: 行人未注意叉车

#### 货物相关 (3)
- CAR001: 货物超载
- CAR002: 货物不稳
- CAR003: 货叉高度不当

#### 环境因素 (4)
- ENV001: 地面湿滑
- ENV002: 照明不足
- ENV003: 通道狭窄
- ENV004: 障碍物遮挡

#### 操作员因素 (4)
- OPR001: 疲劳驾驶
- OPR002: 注意力分散
- OPR003: 操作不当
- OPR004: 判断失误

#### 设备故障 (3)
- EQP001: 刹车系统故障
- EQP002: 转向系统故障
- EQP003: 传感器故障

#### 流程违规 (3)
- PRO001: 未按规定路线行驶
- PRO002: 未进行安全检查
- PRO003: 违反交通规则

## 高级功能

### 集成多个模型

```python
from classifier import EnsembleCollisionClassifier

# 创建多个模型
model1 = HierarchicalCollisionClassifier(**MODEL_CONFIG['hierarchical'])
model2 = MultiLabelCollisionClassifier(**MODEL_CONFIG['multi_label'])
model3 = HierarchicalCollisionClassifier(hidden_dim=128)

# 集成
ensemble = EnsembleCollisionClassifier(
    models=[model1, model2, model3],
    weights=[0.4, 0.35, 0.25],
    ensemble_method='weighted_average'
)

# 预测（带不确定性）
indices, probs, uncertainty = ensemble.predict_top_k(
    features, k=3, return_uncertainty=True
)

# 模型一致性
agreement = ensemble.get_model_agreement(features)
print(f"Model agreement: {agreement.mean():.2%}")
```

### 置信度校准

```python
from classifier.calibration import TemperatureScaling, CalibrationMetrics

# 创建温度缩放
temp_scaling = TemperatureScaling()

# 在验证集上学习温度
temp_scaling.fit(val_logits, val_labels)

# 应用校准
calibrated_probs = temp_scaling(test_logits)

# 评估校准质量
ece = CalibrationMetrics.expected_calibration_error(calibrated_probs, test_labels)
print(f"ECE: {ece:.4f}")
```

### 风险评估

```python
# 预测
result = inference.predict(features, top_k=3)[0]

# 风险评估
risk = inference.get_risk_assessment(result)

print(f"风险分数: {risk['risk_score']:.4f}")
print(f"风险等级: {risk['risk_level']}")  # critical/high/medium/low
print(f"主要原因: {risk['primary_cause']}")
print(f"建议措施:")
for measure in risk['recommended_actions']:
    print(f"  - {measure}")
```

## 性能优化

### 批量推理

```python
# 大批量数据
features_list = [...]  # 10000个样本

# 批量推理
results = inference.batch_predict(
    features_list,
    batch_size=64,
    top_k=3
)
```

### 模型量化

```python
# 动态量化（减少模型大小）
import torch.quantization as quantization

quantized_model = quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

# 推理速度提升2-4倍
```

### GPU加速

```python
# 使用混合精度训练
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in train_loader:
    with autocast():
        outputs = model(batch['features'])
        loss = criterion(outputs, batch['targets'])

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

## 常见问题

### Q: 如何处理类别不平衡？
A: 使用Focal Loss和类别权重：
```python
from classifier.losses import FocalLoss

criterion = FocalLoss(alpha=class_weights, gamma=2.0)
```

### Q: 如何提高小样本类别的性能？
A: 使用数据增强和过采样：
```python
from torch.utils.data import WeightedRandomSampler

# 计算样本权重
sample_weights = compute_sample_weights(dataset)
sampler = WeightedRandomSampler(sample_weights, len(dataset))

train_loader = DataLoader(dataset, sampler=sampler, batch_size=32)
```

### Q: 如何解释模型预测？
A: 使用内置的解释功能：
```python
explanation = inference.explain_prediction(result)
print(explanation)
```

## 最佳实践

1. **数据预处理**: 标准化输入特征
2. **类别权重**: 根据严重程度设置权重
3. **早停**: 防止过拟合
4. **学习率调度**: 使用ReduceLROnPlateau
5. **模型集成**: 结合多个模型提高鲁棒性
6. **置信度校准**: 确保概率输出可靠
7. **定期评估**: 监控混淆矩阵和错误模式

## 参考资料

- [Focal Loss论文](https://arxiv.org/abs/1708.02002)
- [Temperature Scaling论文](https://arxiv.org/abs/1706.04599)
- [PyTorch文档](https://pytorch.org/docs/)
