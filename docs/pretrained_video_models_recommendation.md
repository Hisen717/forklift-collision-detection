# 叉车碰撞检测预训练视频模型推荐

## 概述
本文档推荐适合叉车碰撞检测任务的预训练视频理解模型，这些模型在大规模视频数据集上预训练，可以通过迁移学习快速适配到碰撞检测场景。

---

## 🏆 推荐模型 TOP 3

### 1. VideoMAE (Video Masked Autoencoder) ⭐⭐⭐⭐⭐

**推荐指数：最高**

#### 模型特点
- 自监督预训练，在 Kinetics-400 数据集上训练
- 使用 Masked Autoencoding 技术，学习强大的时空特征
- 适合小样本学习和迁移学习
- 性能优异，参数效率高

#### 模型规格
- **模型大小**: ViT-Base (~86M 参数, ~330MB)
- **输入**: 16帧 x 224x224
- **预训练数据**: Kinetics-400 (24万视频)
- **框架**: PyTorch

#### 下载方式

**方法1: Hugging Face (推荐)**
```python
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

# 加载预训练模型
model = VideoMAEForVideoClassification.from_pretrained(
    "MCG-NJU/videomae-base-finetuned-kinetics"
)
processor = VideoMAEImageProcessor.from_pretrained(
    "MCG-NJU/videomae-base-finetuned-kinetics"
)
```

**方法2: 直接下载权重**
```bash
# 从 Hugging Face Hub 下载
wget https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/resolve/main/pytorch_model.bin
```

#### 在项目中使用

```python
import torch
import torch.nn as nn
from transformers import VideoMAEModel

class CollisionVideoMAE(nn.Module):
    def __init__(self, num_classes=6, freeze_backbone=True):
        super().__init__()

        # 加载预训练 VideoMAE
        self.backbone = VideoMAEModel.from_pretrained(
            "MCG-NJU/videomae-base"
        )

        # ��结backbone参数（可选）
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 自定义分类头
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, pixel_values):
        # 提取视频特征
        outputs = self.backbone(pixel_values)
        features = outputs.last_hidden_state[:, 0]  # CLS token

        # 分类
        logits = self.classifier(features)
        return logits

# 使用示例
model = CollisionVideoMAE(num_classes=6)
model.eval()

# 输入: [batch, channels, frames, height, width]
video_input = torch.randn(1, 3, 16, 224, 224)
output = model(video_input)
```

#### 微调建议
- **数据量**: 500-1000个标注视频片段即可获得良好效果
- **训练时间**:
  - GPU (RTX 3090): ~2-4小时
  - GPU (V100): ~1-2小时
- **学习率**: 1e-4 (backbone), 1e-3 (classifier)
- **Batch size**: 4-8 (取决于GPU内存)

---

### 2. TimeSformer (Time-Space Transformer) ⭐⭐⭐⭐

**推荐指数：高**

#### 模型特点
- Facebook AI 开发的视频理解模型
- 分离时间和空间注意力机制
- 计算效率高，适合实时推理
- 在多个视频理解任务上表现优异

#### 模型规格
- **模型大小**: Base (~121M 参数, ~460MB)
- **输入**: 8帧 x 224x224
- **预训练数据**: Kinetics-400
- **框架**: PyTorch

#### 下载方式

**方法1: Hugging Face**
```python
from transformers import TimesformerModel, TimesformerForVideoClassification

model = TimesformerForVideoClassification.from_pretrained(
    "facebook/timesformer-base-finetuned-k400"
)
```

**方法2: PyTorch Hub**
```python
import torch

model = torch.hub.load(
    'facebookresearch/TimeSformer',
    'timesformer_base_k400',
    pretrained=True
)
```

#### 在项目中使用

```python
import torch
import torch.nn as nn
from transformers import TimesformerModel

class CollisionTimeSformer(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()

        self.backbone = TimesformerModel.from_pretrained(
            "facebook/timesformer-base-finetuned-k400"
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(0.3),
            nn.Linear(768, num_classes)
        )

    def forward(self, pixel_values):
        outputs = self.backbone(pixel_values)
        features = outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(features)
        return logits
```

#### 微调建议
- **数据量**: 800-1500个标注视频
- **训练时间**:
  - GPU (RTX 3090): ~3-5小时
  - GPU (V100): ~2-3小时
- **学习率**: 5e-5
- **Batch size**: 2-4

---

### 3. X3D (Efficient Video Networks) ⭐⭐⭐⭐

**推荐指数：高（特别适合边缘设备）**

#### 模型特点
- Facebook AI 开发的高效视频网络
- 多个版本：X3D-XS, X3D-S, X3D-M, X3D-L
- 计算效率极高，适合边缘部署
- 准确率和速度平衡良好

#### 模型规格
- **模型大小**:
  - X3D-S: ~3.8M 参数 (~15MB) ⚡
  - X3D-M: ~3.8M 参数 (~15MB)
  - X3D-L: ~6.1M 参数 (~24MB)
- **输入**: 13帧 x 160x160 (X3D-S)
- **预训练数据**: Kinetics-400
- **框架**: PyTorch

#### 下载方式

**方法1: TorchVision (推荐)**
```python
import torchvision.models.video as video_models

# X3D-S (最轻量)
model = video_models.x3d_s(pretrained=True)

# X3D-M (平衡)
model = video_models.x3d_m(pretrained=True)

# X3D-L (最准确)
model = video_models.x3d_l(pretrained=True)
```

**方法2: PyTorch Hub**
```python
import torch

model = torch.hub.load(
    'facebookresearch/pytorchvideo',
    'x3d_m',
    pretrained=True
)
```

#### 在项目中使用

```python
import torch
import torch.nn as nn
import torchvision.models.video as video_models

class CollisionX3D(nn.Module):
    def __init__(self, num_classes=6, model_size='m'):
        super().__init__()

        # 加载预训练 X3D
        if model_size == 's':
            self.backbone = video_models.x3d_s(pretrained=True)
        elif model_size == 'm':
            self.backbone = video_models.x3d_m(pretrained=True)
        else:
            self.backbone = video_models.x3d_l(pretrained=True)

        # 替换分类头
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

# 使用示例
model = CollisionX3D(num_classes=6, model_size='m')
model.eval()

# 输入: [batch, channels, frames, height, width]
video_input = torch.randn(1, 3, 13, 160, 160)
output = model(video_input)
```

#### 微调建议
- **数据量**: 300-800个标注视频（小模型需要更少数据）
- **训练时间**:
  - GPU (RTX 3090): ~1-2小时 (X3D-S)
  - GPU (V100): ~0.5-1小时 (X3D-S)
- **学习率**: 1e-3
- **Batch size**: 8-16 (X3D-S), 4-8 (X3D-M)
- **特别适合**: 边缘设备部署（Jetson Nano, Jetson Xavier）

---

## 📊 模型对比总结

| 模型 | 大小 | 准确率 | 速度 | 易用性 | 推荐场景 |
|------|------|--------|------|--------|----------|
| **VideoMAE** | 330MB | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 云端推理，高精度需求 |
| **TimeSformer** | 460MB | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 实时处理，平衡性能 |
| **X3D** | 15-24MB | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 边缘设备，实时推理 |

---

## 🚀 其他可选模型

### 4. SlowFast Networks
- **大小**: ~34M 参数 (~130MB)
- **特点**: 双流网络，一个慢路径捕捉空间语义，一个快路径捕捉运动
- **下载**:
```python
import torch
model = torch.hub.load('facebookresearch/pytorchvideo', 'slowfast_r50', pretrained=True)
```
- **适用**: 需要精细运动分析的场景

### 5. I3D (Inflated 3D ConvNet)
- **大小**: ~12M 参数 (~48MB)
- **特点**: 经典视频理解模型，在 Kinetics 上预训练
- **下载**:
```python
import torchvision.models.video as video_models
model = video_models.i3d_r50(pretrained=True)
```
- **适用**: 基础视频分类任务

### 6. MViT (Multiscale Vision Transformer)
- **大小**: ~36M 参数 (~140MB)
- **特点**: 多尺度视觉Transformer，性能优异
- **下载**:
```python
import torch
model = torch.hub.load('facebookresearch/pytorchvideo', 'mvit_base_16x4', pretrained=True)
```
- **适用**: 高精度需求，计算资源充足

---

## 💡 实施建议

### 推荐方案

**方案A: 云端部署（推荐 VideoMAE）**
- 使用 VideoMAE-Base 作为特征提取器
- 在您的碰撞数据集上微调分类头
- 预期准确率: 85-92%
- 推理速度: 15-20 FPS (V100)

**方案B: 边缘部署（推荐 X3D-M）**
- 使用 X3D-M 进行端到端训练
- 模型量化到 INT8 进一步加速
- 预期准确率: 80-88%
- 推理速度: 25-30 FPS (Jetson Xavier NX)

**方案C: 混合部署（推荐 TimeSformer）**
- TimeSformer 在云端和边缘���有良好表现
- 灵活的帧数配置
- 预期准确率: 83-90%
- 推理速度: 20-25 FPS (RTX 3090)

### 数据准备

```python
# 视频预处理示例
from torchvision.transforms import Compose, Resize, Normalize
from torchvision.transforms import CenterCrop

transform = Compose([
    Resize(256),
    CenterCrop(224),
    Normalize(mean=[0.485, 0.456, 0.406],
              std=[0.229, 0.224, 0.225])
])
```

### 训练流程

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 1. 加载预训练模型
model = CollisionVideoMAE(num_classes=6, freeze_backbone=True)

# 2. 定义损失和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW([
    {'params': model.backbone.parameters(), 'lr': 1e-5},
    {'params': model.classifier.parameters(), 'lr': 1e-3}
])

# 3. 训练循环
for epoch in range(10):
    for videos, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # 验证
    model.eval()
    with torch.no_grad():
        val_acc = evaluate(model, val_loader)
    print(f"Epoch {epoch}, Val Acc: {val_acc:.2f}%")
```

---

## ⏱️ 预估微调时间

### 数据集规模: 1000个标注视频

| 模型 | GPU | ���练时间 | 推理速度 |
|------|-----|----------|----------|
| VideoMAE | V100 | 1-2小时 | 15-20 FPS |
| VideoMAE | RTX 3090 | 2-4小时 | 12-18 FPS |
| TimeSformer | V100 | 2-3小时 | 20-25 FPS |
| TimeSformer | RTX 3090 | 3-5小时 | 15-20 FPS |
| X3D-S | V100 | 0.5-1小时 | 40-50 FPS |
| X3D-M | V100 | 1-1.5小时 | 30-40 FPS |
| X3D-S | RTX 3090 | 1-2小时 | 30-40 FPS |

---

## 📦 依赖安装

```bash
# 基础依赖
pip install torch torchvision torchaudio

# Hugging Face Transformers (VideoMAE, TimeSformer)
pip install transformers

# PyTorchVideo (X3D, SlowFast, MViT)
pip install pytorchvideo

# 视频处理
pip install opencv-python av decord

# 可选：加速训练
pip install accelerate
```

---

## 🎯 最终推荐

**综合考虑您的项目需求，我推荐：**

1. **首选: VideoMAE-Base**
   - 最佳的准确率和迁移学习能力
   - 适合小样本学习
   - Hugging Face 生态完善，易于使用

2. **备选: X3D-M**
   - 如果需要边缘部署
   - 模型小，速度快
   - TorchVision 原生支持

3. **实验: TimeSformer**
   - 作为对比基准
   - 验证不同架构的效果

**建议实施步骤：**
1. 先用 VideoMAE 快速验证可行性（1-2天）
2. 收集和标注 500-1000 个碰撞视频片段（1-2周）
3. 微调模型并评估性能（2-3天）
4. 如需边缘部署，转向 X3D 并进行模型优化（3-5天）

预计总时间：2-3周可完成完整的模型训练和部署。
