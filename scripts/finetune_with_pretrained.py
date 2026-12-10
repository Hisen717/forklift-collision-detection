"""
使用PyTorch预训练模型在叉车数据上微调
支持R3D-18, MC3-18, ResNet-50
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models.video as video_models
import torchvision.models as models
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime


class ForkliftVideoDataset(Dataset):
    """叉车视频数据集"""

    def __init__(self, video_dir, num_frames=16, transform=None):
        self.video_dir = Path(video_dir)
        self.num_frames = num_frames
        self.transform = transform

        # 扫描视频文件
        self.videos = []
        self.labels = []

        # 碰撞视频 (标签=1)
        collision_dir = self.video_dir / "collision"
        if collision_dir.exists():
            for video_file in collision_dir.glob("*.mp4"):
                self.videos.append(video_file)
                self.labels.append(1)

        # 正常视频 (标签=0)
        normal_dir = self.video_dir / "normal"
        if normal_dir.exists():
            for video_file in normal_dir.glob("*.mp4"):
                self.videos.append(video_file)
                self.labels.append(0)

        print(f"[数据集] 找到 {len(self.videos)} 个视频")
        print(f"  - 碰撞: {sum(self.labels)} 个")
        print(f"  - 正常: {len(self.labels) - sum(self.labels)} 个")

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        video_path = self.videos[idx]
        label = self.labels[idx]

        # 读取视频帧
        frames = self.load_video(video_path)

        if self.transform:
            frames = self.transform(frames)

        return frames, label

    def load_video(self, video_path):
        """加载视频并采样固定数量的帧"""
        cap = cv2.VideoCapture(str(video_path))

        # 获取总帧数
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 均匀采样
        if total_frames < self.num_frames:
            # 如果帧数不足，重复最后一帧
            indices = list(range(total_frames)) + [total_frames-1] * (self.num_frames - total_frames)
        else:
            # 均匀��样
            indices = np.linspace(0, total_frames-1, self.num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize to 112x112
                frame = cv2.resize(frame, (112, 112))
                frames.append(frame)

        cap.release()

        # 转换为 (T, H, W, C) -> (C, T, H, W)
        frames = np.array(frames)  # (T, H, W, C)
        frames = frames.transpose(3, 0, 1, 2)  # (C, T, H, W)
        frames = torch.FloatTensor(frames) / 255.0  # 归一化到 [0, 1]

        return frames


class VideoTransform:
    """视频数据增强"""

    def __init__(self, mode='train'):
        self.mode = mode

    def __call__(self, frames):
        # frames: (C, T, H, W)

        if self.mode == 'train':
            # 随机水平翻转
            if torch.rand(1) > 0.5:
                frames = torch.flip(frames, dims=[3])  # 水平翻转

            # 随机亮度调整
            if torch.rand(1) > 0.5:
                brightness_factor = 0.8 + torch.rand(1) * 0.4  # [0.8, 1.2]
                frames = frames * brightness_factor
                frames = torch.clamp(frames, 0, 1)

        # 标准化 (ImageNet统计)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        frames = (frames - mean) / std

        return frames


class CollisionClassifier(nn.Module):
    """碰撞分类器 - 基于预训练模型"""

    def __init__(self, model_name='r3d_18', num_classes=2, pretrained_path=None):
        super().__init__()
        self.model_name = model_name

        if model_name == 'r3d_18':
            # 加载R3D-18
            self.backbone = video_models.r3d_18(pretrained=False)
            if pretrained_path and Path(pretrained_path).exists():
                print(f"[加载] 预训练权重: {pretrained_path}")
                state_dict = torch.load(pretrained_path)
                self.backbone.load_state_dict(state_dict)

            # 替换最后的分类层
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, num_classes)

        elif model_name == 'mc3_18':
            # 加载MC3-18
            self.backbone = video_models.mc3_18(pretrained=False)
            if pretrained_path and Path(pretrained_path).exists():
                print(f"[加载] 预训练权重: {pretrained_path}")
                state_dict = torch.load(pretrained_path)
                self.backbone.load_state_dict(state_dict)

            # 替换最后的分类层
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, num_classes)

        else:
            raise ValueError(f"不支持的模型: {model_name}")

    def forward(self, x):
        return self.backbone(x)


class Trainer:
    """训练器"""

    def __init__(self, model, train_loader, val_loader, device, output_dir):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 优化器和损失函数
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0001)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=3, factor=0.5
        )

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc='训练')
        for videos, labels in pbar:
            videos = videos.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(videos)
            loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for videos, labels in tqdm(self.val_loader, desc='验证'):
                videos = videos.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def train(self, num_epochs=20):
        """完整训练流程"""
        print("\n" + "="*80)
        print("开始训练")
        print("="*80)

        best_acc = 0

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 80)

            # 训练
            train_loss, train_acc = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)

            # 验证
            val_loss, val_acc = self.validate()
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # 学习率调整
            self.scheduler.step(val_acc)

            print(f"\n训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
            print(f"验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                self.save_checkpoint('best_model.pth', epoch, val_acc)
                print(f"[保存] 最佳模型 (准确率: {val_acc:.2f}%)")

            # 定期保存
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth', epoch, val_acc)

        # 保存训练历史
        self.save_history()

        print("\n" + "="*80)
        print(f"训练完成！最佳验证准确率: {best_acc:.2f}%")
        print("="*80)

        return best_acc

    def save_checkpoint(self, filename, epoch, accuracy):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'accuracy': accuracy,
            'history': self.history
        }
        torch.save(checkpoint, self.output_dir / filename)

    def save_history(self):
        """保存训练历史"""
        history_file = self.output_dir / 'training_history.json'
        with open(history_file, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"[保存] 训练历史: {history_file}")


def main():
    print("\n" + "="*80)
    print("叉车碰撞检测 - 预训练模型微调")
    print("="*80)

    # 配置
    config = {
        'model_name': 'r3d_18',  # 'r3d_18' 或 'mc3_18'
        'pretrained_path': 'models/pretrained/pytorch/r3d_18_kinetics400.pth',
        'video_dir': 'data/videos',  # 视频目录
        'num_frames': 16,
        'batch_size': 4,
        'num_epochs': 20,
        'num_workers': 2,
        'output_dir': f'outputs/finetune_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    }

    print("\n配置:")
    for key, value in config.items():
        print(f"  {key}: {value}")

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n设备: {device}")

    # 数据集
    print("\n" + "="*80)
    print("准备数据集")
    print("="*80)

    train_dataset = ForkliftVideoDataset(
        video_dir=config['video_dir'],
        num_frames=config['num_frames'],
        transform=VideoTransform(mode='train')
    )

    val_dataset = ForkliftVideoDataset(
        video_dir=config['video_dir'],
        num_frames=config['num_frames'],
        transform=VideoTransform(mode='val')
    )

    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers']
    )

    # 模型
    print("\n" + "="*80)
    print("创建模型")
    print("="*80)

    model = CollisionClassifier(
        model_name=config['model_name'],
        num_classes=2,
        pretrained_path=config['pretrained_path']
    )

    print(f"[模型] {config['model_name']}")
    print(f"[参数] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=config['output_dir']
    )

    # 开始训练
    best_acc = trainer.train(num_epochs=config['num_epochs'])

    print(f"\n最终结果: 最佳验证准确率 = {best_acc:.2f}%")
    print(f"模型保存在: {config['output_dir']}")


if __name__ == "__main__":
    main()
