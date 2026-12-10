# 双摄像头时空融合网络

本模块实现了用于叉车碰撞原因分析的双摄像头时空融合网络。

## 架构概述

### 1. 双流3D CNN网络
- **共享底层特征提取器**: 使用3D卷积提取时空特征
- **独立高层特征提取器**: 为每个视角学习专门的高层表示

### 2. 时空对齐模块
- 处理不同视角之间的空间和时间差异
- 使用可学习的变换矩阵进行对齐
- LSTM用于时序建模

### 3. 跨视角注意力融合
- 多头注意力机制融合两个视角的信息
- 自动学习视角间的相关性
- 残差连接和层归一化

### 4. 视角重要性动态加权
- 根据场景自适应调整每个视角的权重
- 处理遮挡、光照变化等情况

### 5. 视角一致性损失
- 确保两个视角学习到一致的特征表示
- 使用余弦相似度度量

## 使用方法

### 训练

```python
from analysis.dual_camera import (
    DualCameraFusionNetwork,
    DualCameraTrainer,
    DualCameraDataset
)
from torch.utils.data import DataLoader

# 创建数据集
train_dataset = DualCameraDataset(
    data_dir='path/to/data',
    split='train',
    clip_length=16,
    img_size=(224, 224)
)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

# 创建模型
model = DualCameraFusionNetwork(
    num_classes=24,
    use_attention=True,
    use_weighting=True
)

# 训练
trainer = DualCameraTrainer(model, device='cuda')
trainer.train(train_loader, val_loader, num_epochs=100, save_dir='checkpoints')
```

### 推理

```python
from analysis.dual_camera import DualCameraInference

# 创建推理引擎
inference = DualCameraInference(
    model_path='checkpoints/best_model.pth',
    device='cuda'
)

# 预测
result = inference.predict(
    view1_path='video1.mp4',
    view2_path='video2.mp4'
)

print(f"Predicted: {result['class_name']}")
print(f"Confidence: {result['confidence']:.4f}")
```

## 模型特点

1. **端到端训练**: 从原始视频到碰撞原因分类
2. **多视角融合**: 充分利用双摄像头信息
3. **时空建模**: 3D CNN捕获时序和空间特征
4. **注意力机制**: 自适应融合不同视角
5. **一致性约束**: 确保视角间特征对齐

## 文件说明

- `dual_stream_network.py`: 双流3D CNN和各个融合模块
- `fusion_network.py`: 完整融合网络和损失函数
- `trainer.py`: 训练器和数据集
- `inference.py`: 推理引擎
- `train_example.py`: 训练示例脚本
- `inference_example.py`: 推理示例脚本

## 依赖

- PyTorch >= 1.10
- torchvision
- numpy
- opencv-python
- tqdm
