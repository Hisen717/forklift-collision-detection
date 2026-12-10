# 预训练视频模型快速开始指南

## 📋 目录
1. [环境准备](#环境准备)
2. [模型选择](#模型选择)
3. [快速推理](#快速推理)
4. [模型微调](#模型微调)
5. [常见问题](#常见问题)

---

## 环境准备

### 1. 安装依赖

```bash
# 基础依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Hugging Face Transformers (VideoMAE, TimeSformer)
pip install transformers

# PyTorchVideo (X3D, SlowFast)
pip install pytorchvideo

# 视频处理
pip install opencv-python
pip install decord  # 可选，但强烈推荐（更快的视频加载）

# 其他工具
pip install tqdm numpy
```

### 2. 验证安装

```python
import torch
import torchvision
from transformers import VideoMAEModel

print(f"PyTorch: {torch.__version__}")
print(f"TorchVision: {torchvision.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
```

---

## 模型选择

### 推荐决策树

```
需要边缘部署？
├─ 是 → X3D-S/M (15-24MB, 30+ FPS)
└─ 否
   ├─ 需要最高精度？
   │  └─ 是 → VideoMAE (330MB, 15-20 FPS)
   └─ 需要平衡性能？
      └─ 是 → TimeSformer (460MB, 20-25 FPS)
```

### 模型对比

| 场景 | 推荐模型 | 理由 |
|------|----------|------|
| 云端高精度 | VideoMAE | 最佳准确率，小样本学习能力强 |
| 实时监控 | X3D-M | 速度快，资源占用低 |
| 边缘设备 | X3D-S | 极小模型，适合 Jetson 等设备 |
| 研究实验 | TimeSformer | 架构新颖，可解释性好 |

---

## 快速推理

### 方法1: 使用封装好的模型

```python
from vision.models.pretrained_video_models import create_collision_model
from vision.preprocessing.video_loader import load_and_preprocess_video
import torch

# 1. 创建模型
model = create_collision_model(
    model_type='videomae',  # 或 'timesformer', 'x3d'
    num_classes=6,
    pretrained=True
)
model.eval()

# 2. 加载视频
video = load_and_preprocess_video(
    'path/to/collision_video.mp4',
    model_type='videomae'
)

# 3. 推理
with torch.no_grad():
    output = model(video.unsqueeze(0))  # 添加 batch 维度
    probs = torch.softmax(output, dim=1)
    pred_class = probs.argmax(dim=1).item()

# 4. 解析结果
CLASSES = ['blind_spot', 'speeding', 'pedestrian',
           'cargo_drop', 'improper_operation', 'equipment_failure']
print(f"预测类别: {CLASSES[pred_class]}")
print(f"置信度: {probs[0][pred_class]:.2%}")
```

### 方法2: 直接使用 Hugging Face 模型

```python
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
import torch
import numpy as np

# 加载模型和处理器
model = VideoMAEForVideoClassification.from_pretrained(
    "MCG-NJU/videomae-base-finetuned-kinetics"
)
processor = VideoMAEImageProcessor.from_pretrained(
    "MCG-NJU/videomae-base-finetuned-kinetics"
)

# 准备视频数据 (示例)
# video: numpy array [frames, height, width, channels]
video = np.random.randint(0, 255, (16, 224, 224, 3), dtype=np.uint8)

# 预处理
inputs = processor(list(video), return_tensors="pt")

# 推理
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predicted_class = logits.argmax(-1).item()

print(f"预测类别 ID: {predicted_class}")
```

### 方法3: 使用 TorchVision X3D

```python
import torchvision.models.video as video_models
import torch

# 加载预训练 X3D
model = video_models.x3d_m(pretrained=True)
model.eval()

# 准备输入 [batch, channels, frames, height, width]
video = torch.randn(1, 3, 13, 160, 160)

# 推理
with torch.no_grad():
    output = model(video)
    pred = output.argmax(dim=1)

print(f"预测: {pred.item()}")
```

---

## 模型微调

### 完整训练流程

```python
from vision.training.train_pretrained_models import VideoCollisionTrainer
from torch.utils.data import DataLoader
from vision.preprocessing.video_loader import CollisionVideoDataset

# 1. 准备数据
train_videos = ['video1.mp4', 'video2.mp4', ...]
train_labels = [0, 1, 2, ...]  # 碰撞类型标签

val_videos = ['val1.mp4', 'val2.mp4', ...]
val_labels = [0, 1, ...]

# 2. 创建数据加载器
train_dataset = CollisionVideoDataset(train_videos, train_labels)
val_dataset = CollisionVideoDataset(val_videos, val_labels)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# 3. 创建训练器
trainer = VideoCollisionTrainer(
    model_type='videomae',
    num_classes=6,
    device='cuda',
    output_dir='./checkpoints/videomae'
)

# 4. 开始训练
trainer.train(
    train_loader=train_loader,
    val_loader=val_loader,
    num_epochs=10,
    learning_rate=1e-4
)

# 5. 评估模型
test_loader = DataLoader(test_dataset, batch_size=4)
results = trainer.evaluate(test_loader)
print(f"测试准确率: {results['overall_accuracy']:.2f}%")
```

### 渐进式微调策略

```python
# 阶段1: 只训练分类头 (2-3 epochs)
model = create_collision_model('videomae', freeze_backbone=True)
# ... 训练 ...

# 阶段2: 解冻最后几层 (3-5 epochs)
model.unfreeze_backbone(num_layers=4)
# ... 继续训练，使用更小的学习率 ...

# 阶段3: 全模型微调 (2-3 epochs)
model.unfreeze_backbone()
# ... 最终微调 ...
```

---

## 实战示例

### 示例1: 批量处理视频

```python
from pathlib import Path
from vision.models.pretrained_video_models import create_collision_model
from vision.preprocessing.video_loader import load_and_preprocess_video
import torch

# 加载模型
model = create_collision_model('x3d', model_size='m', pretrained=True)
model.eval()
model.cuda()

# 批量处理
video_dir = Path('./collision_videos')
results = []

for video_path in video_dir.glob('*.mp4'):
    # 加载视频
    video = load_and_preprocess_video(str(video_path), 'x3d')

    if video is None:
        continue

    # 推理
    with torch.no_grad():
        output = model(video.unsqueeze(0).cuda())
        prob = torch.softmax(output, dim=1)
        pred_class = prob.argmax(dim=1).item()
        confidence = prob[0][pred_class].item()

    results.append({
        'video': video_path.name,
        'class': pred_class,
        'confidence': confidence
    })

    print(f"{video_path.name}: 类别 {pred_class}, 置信度 {confidence:.2%}")

# 保存结果
import json
with open('predictions.json', 'w') as f:
    json.dump(results, f, indent=2)
```

### 示例2: 实时视频流处理

```python
import cv2
import torch
from collections import deque
from vision.models.pretrained_video_models import create_collision_model
from vision.preprocessing.video_loader import VideoTransform

# 初始化
model = create_collision_model('x3d', model_size='s', pretrained=True)
model.eval()
model.cuda()

transform = VideoTransform(model_type='x3d', augment=False)
frame_buffer = deque(maxlen=13)  # X3D-S 需要 13 帧

# 打开视频流
cap = cv2.VideoCapture(0)  # 或视频文件路径

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 预处理帧
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (160, 160))
    frame_buffer.append(frame_resized)

    # 当缓冲区满时进行推理
    if len(frame_buffer) == 13:
        # 转换为 tensor
        video = np.array(list(frame_buffer))
        video_tensor = transform(video).unsqueeze(0).cuda()

        # 推理
        with torch.no_grad():
            output = model(video_tensor)
            prob = torch.softmax(output, dim=1)
            pred_class = prob.argmax(dim=1).item()
            confidence = prob[0][pred_class].item()

        # 显示结果
        cv2.putText(
            frame,
            f"Class: {pred_class}, Conf: {confidence:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow('Collision Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 示例3: 模型性能对比

```python
import time
import torch
from vision.models.pretrained_video_models import create_collision_model

models = {
    'VideoMAE': create_collision_model('videomae', pretrained=False),
    'TimeSformer': create_collision_model('timesformer', pretrained=False),
    'X3D-S': create_collision_model('x3d', model_size='s', pretrained=False),
    'X3D-M': create_collision_model('x3d', model_size='m', pretrained=False),
}

# 准备测试数据
test_inputs = {
    'VideoMAE': torch.randn(1, 3, 16, 224, 224),
    'TimeSformer': torch.randn(1, 3, 8, 224, 224),
    'X3D-S': torch.randn(1, 3, 13, 160, 160),
    'X3D-M': torch.randn(1, 3, 13, 160, 160),
}

print("模型性能对比:")
print("-" * 60)

for name, model in models.items():
    model.eval()
    model.cuda()
    input_data = test_inputs[name].cuda()

    # 预热
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_data)

    # 测速
    torch.cuda.synchronize()
    start = time.time()

    with torch.no_grad():
        for _ in range(100):
            _ = model(input_data)

    torch.cuda.synchronize()
    elapsed = time.time() - start

    # 统计
    params = sum(p.numel() for p in model.parameters()) / 1e6
    fps = 100 / elapsed

    print(f"{name:15s} | 参数: {params:6.2f}M | FPS: {fps:6.2f}")

print("-" * 60)
```

---

## 常见问题

### Q1: 显存不足怎么办？

**解决方案:**
1. 减小 batch size
2. 使用梯度累积
3. 使用混合精度训练
4. 选择更小的模型 (X3D-S)

```python
# 混合精度训练
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for videos, labels in train_loader:
    optimizer.zero_grad()

    with autocast():
        outputs = model(videos)
        loss = criterion(outputs, labels)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### Q2: 训练速度太慢？

**优化建议:**
1. 使用 Decord 加载视频（比 OpenCV 快 3-5倍）
2. 增加 DataLoader 的 num_workers
3. 使用 SSD 存储训练数据
4. 启用 cudnn benchmark

```python
import torch
torch.backends.cudnn.benchmark = True

train_loader = DataLoader(
    dataset,
    batch_size=4,
    num_workers=8,  # 增加工作进程
    pin_memory=True,  # 加速数据传输
    prefetch_factor=2
)
```

### Q3: 如何处理不平衡数据？

```python
from torch.utils.data import WeightedRandomSampler

# 计算类别权重
class_counts = [100, 200, 50, 150, 80, 120]  # 每类样本数
weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
sample_weights = weights[labels]

# 创建采样器
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(dataset, batch_size=4, sampler=sampler)
```

### Q4: 如何导出模型用于部署？

```python
# 导出为 TorchScript
model.eval()
example_input = torch.randn(1, 3, 16, 224, 224)
traced_model = torch.jit.trace(model, example_input)
traced_model.save('collision_model.pt')

# 导出为 ONNX
torch.onnx.export(
    model,
    example_input,
    'collision_model.onnx',
    input_names=['video'],
    output_names=['logits'],
    dynamic_axes={'video': {0: 'batch'}}
)
```

### Q5: 推理结果不稳定？

**检查清单:**
1. 确保使用 `model.eval()`
2. 视频预处理一致性
3. 使用足够的帧数
4. 检查标准化参数

```python
# 正确的推理流程
model.eval()
with torch.no_grad():
    # 禁用 dropout 和 batch norm
    output = model(video)
```

---

## 下一步

1. **数据准备**: 收集和标注 500-1000 个碰撞视频
2. **基线训练**: 使用 VideoMAE 快速建立基线
3. **模型优化**: 根据部署需求选择合适模型
4. **性能评估**: 在真实场景中测试
5. **持续改进**: 收集困难样本，增量训练

---

## 参考资源

- [VideoMAE 论文](https://arxiv.org/abs/2203.12602)
- [TimeSformer 论文](https://arxiv.org/abs/2102.05095)
- [X3D 论文](https://arxiv.org/abs/2004.04730)
- [Hugging Face Transformers 文档](https://huggingface.co/docs/transformers)
- [PyTorchVideo 文档](https://pytorchvideo.org/)

---

**需要帮助？** 查看项目文档或提交 Issue。
