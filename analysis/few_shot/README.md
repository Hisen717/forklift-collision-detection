# Few-Shot Learning Framework for Collision Type Recognition

少样本学习框架，支持对比学习和快速适应的碰撞类型识别。

## 目录结构

```
few_shot/
├── __init__.py                    # 模块初始化
├── contrastive_learning.py        # 对比学习框架（SimCLR, MoCo v3）
├── prototypical_networks.py       # 原型网络
├── meta_learning.py               # 元学习优化器（MAML, Reptile）
├── data_augmentation.py           # 数据增强策略
├── fast_adaptation.py             # 快速适应模块
├── pretrain.py                    # 自监督预训练脚本
├── finetune.py                    # Few-shot微调脚本
└── README.md                      # 本文档
```

## 核心功能

### 1. 对比学习框架

支持两种主流对比学习方法：

#### SimCLR
- 多模态对比学习（视频+IMU+音频）
- 时序对比学习（时间一致性约束）
- NT-Xent损失函数
- 可配置的温度参数和投影维度

#### MoCo v3
- 动量编码器机制
- 队列式负样本存储
- 更稳定的训练过程
- 适合大规模数据集

**使用示例：**

```python
from few_shot.contrastive_learning import SimCLRFramework, MultiModalEncoder

# 创建编码器
encoder = MultiModalEncoder(
    video_dim=2048,
    imu_dim=128,
    audio_dim=512,
    output_dim=512
)

# 创建SimCLR框架
model = SimCLRFramework(
    encoder,
    projection_dim=128,
    temperature=0.07,
    use_temporal=True
)

# 训练
outputs = model(view1, view2, temporal_x1, temporal_x2)
loss = outputs['total_loss']
```

### 2. 原型网络

支持三种原型网络变体：

- **基础原型网络**：计算类原型，基于距离分类
- **转导式原型网络**：利用查询集优化原型
- **层次化原型网络**：支持粗粒度和细粒度分类

**使用示例：**

```python
from few_shot.prototypical_networks import PrototypicalNetwork

proto_net = PrototypicalNetwork(
    encoder,
    distance_metric='euclidean',
    temperature=1.0
)

# 5-way 5-shot分类
outputs = proto_net(
    support_data,
    support_labels,
    query_data,
    query_labels
)

print(f"Accuracy: {outputs['accuracy']:.4f}")
```

### 3. 元学习优化器

#### MAML (Model-Agnostic Meta-Learning)
- 模型无关的元学习
- 支持一阶和二阶近似
- 快速适应新任务

#### Reptile
- 更简单的元学习算法
- 不需要二阶导数
- 计算效率更高

**使用示例：**

```python
from few_shot.meta_learning import MetaLearningTrainer

trainer = MetaLearningTrainer(
    model,
    algorithm='maml',
    inner_lr=0.01,
    outer_lr=0.001,
    n_inner_steps=5
)

# 元训练
metrics = trainer.train_epoch(task_sampler, n_tasks=100)

# 快速适应
adapted_model = trainer.optimizer.adapt(support_data, support_labels)
```

### 4. 数据增强策略

#### 时序增强
- **抖动（Jitter）**：添加随机噪声
- **缩放（Scaling）**：随机缩放幅度
- **旋转（Rotation）**：3轴传感器旋转
- **时间扭曲（Time Warp）**：非线性时间变换
- **窗口切片（Window Slice）**：随机时间窗口

#### 空间增强
- **特征Dropout**：随机丢弃特征
- **Mixup**：样本混合
- **CutMix**：特征混合

#### 模态Dropout
- 随机丢弃某些模态
- 增强模型鲁棒性
- 支持缺失模态推理

**使用示例：**

```python
from few_shot.data_augmentation import MultiModalAugmentation

augmentation = MultiModalAugmentation(
    modality_dropout_prob=0.3
)

# 创建对比学习样本对
view1, view2 = augmentation.create_contrastive_pair(
    video, imu, audio
)
```

### 5. 快速适应模块

支持多种快速适应策略：

- **微调适应**：在支持集上微调分类器
- **原型适应**：基于类原型更新分类器
- **权重生成适应**：动态生成分类器权重
- **增量学习**：添加新类别而不忘记旧类别

**附加功能：**
- 情节记忆（Episodic Memory）
- 自适应阈值（Adaptive Threshold）
- 支持1-shot到5-shot

**使用示例：**

```python
from few_shot.fast_adaptation import FastAdaptationModule

fast_adapt = FastAdaptationModule(
    encoder,
    n_classes=5,
    adaptation_lr=0.01,
    n_adaptation_steps=10
)

# 快速适应
adapted_model = fast_adapt.adapt(
    support_data,
    support_labels,
    adaptation_method='prototype'
)

# 预测
outputs = adapted_model(query_data)
```

## 训练流程

### 阶段1：自监督预训练

使用对比学习在大量无标签数据上预训练编码器。

```bash
python pretrain.py \
    --data_dir /path/to/data \
    --output_dir ./pretrained_models \
    --framework simclr \
    --batch_size 32 \
    --epochs 100 \
    --lr 0.001 \
    --temperature 0.07 \
    --use_temporal
```

**参数说明：**
- `--framework`: 选择simclr或moco
- `--use_temporal`: 启用时序对比学习
- `--temperature`: 对比学习温度参数
- `--projection_dim`: 投影头输出维度

### 阶段2：Few-Shot微调

在预训练模型基础上进行少样本微调。

```bash
python finetune.py \
    --data_dir /path/to/data \
    --pretrained_model ./pretrained_models/simclr_best.pth \
    --output_dir ./fewshot_models \
    --method prototypical \
    --n_way 5 \
    --n_support 5 \
    --n_query 15 \
    --n_train_tasks 1000 \
    --n_test_tasks 100
```

**参数说明：**
- `--method`: 选择prototypical, maml, reptile, fast_adapt
- `--n_way`: N-way分类
- `--n_support`: 每类支持样本数（K-shot）
- `--n_query`: 每类查询样本数

## 技术创新点

### 1. 多模态对比学习

- **跨模态正负样本对**：同一样本的不同模态为正样本对
- **模态不变性学习**：学习跨模态的共享表示
- **模态互补性**：利用多模态信息提升表示质量

### 2. 时序对比学习

- **时间一致性约束**：相邻时间窗口的特征应该相似
- **时序编码器**：使用LSTM捕获时序依赖
- **全局-局部对比**：同时学习序列级和帧级特征

### 3. 快速适应机制

- **多策略适应**：支持微调、原型、权重生成等多种方法
- **情节记忆**：存储代表性样本加速适应
- **自适应阈值**：根据支持集动态调整分类阈值
- **增量学习**：支持持续学习新类别

## 性能指标

### Few-Shot分类准确率

| 方法 | 5-way 1-shot | 5-way 5-shot |
|------|--------------|--------------|
| Prototypical Network | 65-75% | 80-90% |
| MAML | 70-80% | 85-92% |
| Fast Adaptation | 68-78% | 82-91% |

### 训练效率

- **预训练**：100 epochs，约8-12小时（单GPU）
- **Few-shot微调**：1000 tasks，约1-2小时
- **快速适应**：10 steps，<1秒

## 应用场景

### 1. 新碰撞类型识别

当出现新的碰撞类型时，只需少量样本即可快速适应：

```python
# 收集5个新类型样本
new_collision_samples = collect_samples(collision_type='new_type', n_samples=5)

# 快速适应
adapted_model = fast_adapt.adapt(
    new_collision_samples,
    labels=[new_type_id] * 5,
    adaptation_method='prototype'
)

# 立即可用
predictions = adapted_model(query_samples)
```

### 2. 跨场景迁移

在新的工厂环境中快速部署：

```python
# 在新环境收集少量标注数据
new_env_samples = collect_samples(environment='factory_B', n_samples=25)

# 元学习适应
trainer = MetaLearningTrainer(model, algorithm='maml')
adapted_model = trainer.optimizer.adapt(new_env_samples, labels)

# 部署
deploy_model(adapted_model, target_environment='factory_B')
```

### 3. 持续学习

随着时间推移，系统可以持续学习新的碰撞模式：

```python
# 增量添加新类别
fast_adapt.incremental_learning(
    new_class_data=new_samples,
    new_class_labels=new_labels,
    old_class_data=memory_samples,  # 防止遗忘
    old_class_labels=memory_labels
)
```

## 依赖项

```
torch>=1.10.0
numpy>=1.20.0
tqdm>=4.60.0
learn2learn>=0.1.7  # 元学习库（可选）
```

## 引用

如果使用本框架，请引用以下论文：

- **SimCLR**: Chen et al. "A Simple Framework for Contrastive Learning of Visual Representations" (ICML 2020)
- **MoCo v3**: Chen et al. "An Empirical Study of Training Self-Supervised Vision Transformers" (ICCV 2021)
- **Prototypical Networks**: Snell et al. "Prototypical Networks for Few-shot Learning" (NeurIPS 2017)
- **MAML**: Finn et al. "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks" (ICML 2017)

## 联系方式

如有问题或建议，请联系开发团队。

## 许可证

本项目采用MIT许可证。
