# Transformer-based Multimodal Fusion Architecture

## 概述

本模块实现了基于Transformer的多模态融合架构，用于叉车碰撞检测系统。整合视频、传感器和环境数据，实现高精度的碰撞预测和风险评估。

## 核心创新点

### 1. Cross-Modal Attention（跨模态注意力）
- 使用注意力机制实现模态间的信息交互
- 相比简单拼接，能够学习模态间的复杂关系
- 支持多层级的跨模态融合

### 2. Dynamic Weight Learning（动态权重学习）
- 根据数据质量自适应调整各模态权重
- 质量评估网络自动评估每个模态的可靠性
- 权重生成网络动态分配融合权重

### 3. Missing Modality Robustness（缺失模态鲁棒性）
- 训练时模态Dropout提高鲁棒性
- 推理时模态插补处理缺失数据
- 置信度评估量化预测可靠性

### 4. Temporal Alignment（时间对齐）
- 处理不同采样率的数据（视频30fps vs 传感器100Hz）
- 支持线性插值、可学习插值、注意力对齐三种策略
- 自适应采样根据场景复杂度动态调整采样率

## 架构组件

### 文件结构

```
analysis/fusion/
├── __init__.py
├── transformer_fusion.py      # 核心Transformer融合模型
├── training_pipeline.py       # 训练和推理管道
├── temporal_alignment.py      # 时间对齐模块
├── missing_modality.py        # 缺失模态处理
└── integrated_system.py       # 完整系统集成
```

### 主要模块

#### 1. TransformerMultimodalFusion
核心融合网络，包含：
- VideoFeatureExtractor: 3D CNN提取视频时空特征
- SensorFeatureEncoder: 1D CNN处理时序传感器数据
- EnvironmentEncoder: MLP编码环境特征
- CrossModalAttention: 跨模态注意力机制
- DynamicWeightLearner: 动态权重学习

#### 2. TemporalAligner
时间对齐模块，支持：
- 线性插值对齐
- 可学习插值对齐
- 基于注意力的对齐

#### 3. RobustMultimodalFusion
鲁棒融合模块，包含：
- ModalityDropout: 训练时模态随机丢弃
- ModalityImputation: 缺失模态插补
- ModalityConfidenceEstimator: 置信度评估

#### 4. IntegratedMultimodalSystem
完整系统集成，提供端到端的推理接口

## 使用方法

### 1. 创建模型

```python
from analysis.fusion.integrated_system import create_system, SystemConfig

# 配置参数
config = SystemConfig(
    d_model=256,
    num_heads=8,
    num_fusion_layers=3,
    video_fps=30,
    sensor_hz=100,
    temporal_length=16,
    num_risk_classes=5
)

# 创建系统
system = create_system(config)
```

### 2. 训练模型

```python
from analysis.fusion.training_pipeline import MultimodalTrainer
from torch.utils.data import DataLoader

# 准备数据
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# 创建训练器
trainer = MultimodalTrainer(
    model=system.transformer_fusion,
    train_loader=train_loader,
    val_loader=val_loader,
    device=device,
    learning_rate=1e-4
)

# 训练
trainer.train(num_epochs=50)
```

### 3. 推理

```python
# 加载模型
from analysis.fusion.integrated_system import load_pretrained_system

system = load_pretrained_system('checkpoints/best_model.pth')

# 准备输入数据
video = torch.randn(1, 3, 16, 224, 224)  # [B, C, T, H, W]
sensor = torch.randn(1, 16, 10)          # [B, T, D_sensor]
env = torch.randn(1, 8)                  # [B, D_env]

# 推理
result = system.inference(video=video, sensor=sensor, env=env)

print(f"Collision detected: {result['collision_detected']}")
print(f"Collision probability: {result['collision_probability']:.4f}")
print(f"Risk level: {result['risk_level']}")
print(f"Modality weights: {result['modality_weights']}")
print(f"Confidence: {result['confidence']:.4f}")
```

### 4. 处理缺失模态

```python
# 只有传感器和环境数据（视频缺失）
result = system.inference(video=None, sensor=sensor, env=env)

print(f"Missing modalities: {result['missing_modalities']}")
print(f"Confidence: {result['confidence']:.4f}")
```

## 输入数据格式

### 视频数据
- 格式: `[Batch, Channels, Time, Height, Width]`
- 示例: `[4, 3, 16, 224, 224]`
- 说明: RGB视频，16帧，224x224分辨率

### 传感器数据
- 格式: `[Batch, Time, Features]`
- 示例: `[4, 16, 10]`
- 特征包括: 速度、加速度、GPS、陀螺仪、接近传感器、负载传感器等

### 环境数据
- 格式: `[Batch, Features]`
- 示例: `[4, 8]`
- 特征包括: 温度、湿度、光照、地面状况、天气等

## 输出结果

```python
{
    'collision_detected': bool,           # 是否检测到碰撞
    'collision_probability': float,       # 碰撞概率 [0, 1]
    'risk_level': str,                    # 风险等级: minimal/low/medium/high/critical
    'risk_scores': dict,                  # 各风险等级的概率分布
    'modality_weights': dict,             # 各模态的融合权重
    'confidence': float,                  # 预测置信度 [0, 1]
    'missing_modalities': list            # 缺失的模态列表
}
```

## 模型参数

### 默认配置
- d_model: 256 (特征维度)
- num_heads: 8 (注意力头数)
- num_fusion_layers: 3 (融合层数)
- dropout: 0.1
- 总参数量: ~15M
- 模型大小: ~60MB (FP32)

### 性能指标
- 推理速度: ~50ms/sample (GPU)
- 内存占用: ~2GB (batch_size=8)
- 支持批处理推理

## 训练策略

### 损失函数
- Focal Loss: 处理类别不平衡
- Cross Entropy: 风险等级分类
- 组合损失: `loss = collision_loss + 0.5 * risk_loss`

### 优化器
- AdamW (weight_decay=1e-5)
- 学习率: 1e-4
- 调度器: CosineAnnealingWarmRestarts

### 数据增强
- 模态Dropout (p=0.3)
- 时序采样
- 随机裁剪和翻转（视频）

## 扩展性

### 添加新模态
1. 创建特征编码器
2. 在`TransformerMultimodalFusion`中注册
3. 更新`DynamicWeightLearner`的模态数量
4. 调整融合层配置

### 自定义对齐策略
继承`TemporalAligner`并实现自定义对齐方法：

```python
class CustomAligner(TemporalAligner):
    def _custom_alignment(self, features, target_length):
        # 实现自定义对齐逻辑
        pass
```

## 依赖项

```
torch>=2.1.0
torchvision>=0.16.0
einops>=0.7.0
numpy>=1.24.0
```

## 测试

运行单元测试：

```bash
# 测试Transformer融合
python analysis/fusion/transformer_fusion.py

# 测试时间对齐
python analysis/fusion/temporal_alignment.py

# 测试缺失模态处理
python analysis/fusion/missing_modality.py

# 测试完整系统
python analysis/fusion/integrated_system.py
```

## 性能优化建议

1. **使用混合精度训练**: 启用AMP加速训练
2. **梯度累积**: 小显存时使用梯度累积
3. **模型量化**: 部署时使用INT8量化
4. **ONNX导出**: 转换为ONNX格式提高推理速度

## 引用

如果使用本架构，请引用：

```
Transformer-based Multimodal Fusion for Forklift Collision Detection
- Cross-Modal Attention Mechanism
- Dynamic Weight Learning
- Missing Modality Robustness
```

## 许可证

MIT License

## 作者

多模态融合架构专家 - 叉车碰撞检测项目

## 更新日志

- v1.0.0 (2026-03-09): 初始版本
  - 实现Transformer多模态融合
  - 添加时间对齐模块
  - 实现缺失模态鲁棒性
  - 完整的训练和推理管道
