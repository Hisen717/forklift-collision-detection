"""
双摄像头融合网络训练脚本
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
import json
from tqdm import tqdm

from .fusion_network import DualCameraFusionNetwork, DualCameraLoss


class DualCameraDataset(Dataset):
    """双摄像头数据集"""

    def __init__(self, data_dir: str, split: str = 'train',
                 clip_length: int = 16, img_size: Tuple[int, int] = (224, 224)):
        """
        Args:
            data_dir: 数据目录
            split: 'train', 'val', 或 'test'
            clip_length: 视频片段长度（帧数）
            img_size: 图像尺寸 (H, W)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.clip_length = clip_length
        self.img_size = img_size

        # 加载数据列表
        self.samples = self._load_samples()

    def _load_samples(self):
        """加载样本列表"""
        # 这里假设数据组织为：
        # data_dir/
        #   train/
        #     view1/
        #     view2/
        #     labels.json
        samples = []

        split_dir = self.data_dir / self.split
        labels_file = split_dir / 'labels.json'

        if labels_file.exists():
            with open(labels_file, 'r') as f:
                labels_data = json.load(f)

            for item in labels_data:
                samples.append({
                    'view1_path': split_dir / 'view1' / item['view1'],
                    'view2_path': split_dir / 'view2' / item['view2'],
                    'label': item['label']
                })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 加载视频片段（这里简化处理，实际需要视频加载逻辑）
        # view1 = self._load_video(sample['view1_path'])
        # view2 = self._load_video(sample['view2_path'])

        # 占位符：返回随机数据
        view1 = torch.randn(3, self.clip_length, *self.img_size)
        view2 = torch.randn(3, self.clip_length, *self.img_size)
        label = sample['label']

        return view1, view2, label


class DualCameraTrainer:
    """双摄像头网络训练器"""

    def __init__(self, model: DualCameraFusionNetwork, device: str = 'cuda',
                 learning_rate: float = 1e-4, consistency_weight: float = 0.1):
        """
        初始化训练器

        Args:
            model: 融合网络模型
            device: 训练设备
            learning_rate: 学习率
            consistency_weight: 一致性损失权重
        """
        self.model = model.to(device)
        self.device = device

        # 损失函数
        self.criterion = DualCameraLoss(
            num_classes=model.classifier[-1].out_features,
            consistency_weight=consistency_weight
        )

        # 优化器
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate,
                                     weight_decay=1e-4)

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=1e-6
        )

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()

        total_loss = 0.0
        total_ce_loss = 0.0
        total_cons_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')
        for batch in pbar:
            # 处理不同的数据格式
            if len(batch) == 3:
                # 单视频格式: (video, label, info)
                video, labels, info = batch
                if isinstance(labels, dict):
                    labels = labels['label'] if 'label' in labels else labels
                # 将单视频分成两个视图（模拟双摄像头）
                view1 = video.to(self.device)
                view2 = video.to(self.device)  # 暂时使用相同视频
                if isinstance(labels, (list, tuple)):
                    labels = torch.tensor(labels).to(self.device)
                else:
                    labels = labels.to(self.device)
            else:
                # 双摄像头格式: (view1, view2, labels)
                view1, view2, labels = batch
                view1 = view1.to(self.device)
                view2 = view2.to(self.device)
                labels = labels.to(self.device)

            # 前向传播
            outputs = self.model(view1, view2, return_features=True)

            # 计算损失
            losses = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            losses['total_loss'].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # 统计
            total_loss += losses['total_loss'].item()
            total_ce_loss += losses['ce_loss'].item()
            total_cons_loss += losses['consistency_loss'].item()

            _, predicted = outputs['logits'].max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': losses['total_loss'].item(),
                'acc': 100. * correct / total
            })

        metrics = {
            'loss': total_loss / len(train_loader),
            'ce_loss': total_ce_loss / len(train_loader),
            'cons_loss': total_cons_loss / len(train_loader),
            'accuracy': 100. * correct / total
        }

        return metrics

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """验证"""
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                # 处理不同的数据格式
                if len(batch) == 3:
                    # 单视频格式: (video, label, info)
                    video, labels, info = batch
                    if isinstance(labels, dict):
                        labels = labels['label'] if 'label' in labels else labels
                    # 将单视频分成两个视图（模拟双摄像头）
                    view1 = video.to(self.device)
                    view2 = video.to(self.device)
                    if isinstance(labels, (list, tuple)):
                        labels = torch.tensor(labels).to(self.device)
                    else:
                        labels = labels.to(self.device)
                else:
                    # 双摄像头格式: (view1, view2, labels)
                    view1, view2, labels = batch
                    view1 = view1.to(self.device)
                    view2 = view2.to(self.device)
                    labels = labels.to(self.device)

                # 前向传播
                outputs = self.model(view1, view2, return_features=True)

                # 计算损失
                losses = self.criterion(outputs, labels)
                total_loss += losses['total_loss'].item()

                # 统计准确率
                _, predicted = outputs['logits'].max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        metrics = {
            'loss': total_loss / len(val_loader),
            'accuracy': 100. * correct / total
        }

        return metrics

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int, save_dir: str):
        """完整训练流程"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        best_val_acc = 0.0

        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch + 1}/{num_epochs}')

            # 训练
            train_metrics = self.train_epoch(train_loader)
            print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.2f}%")

            # 验证
            val_metrics = self.validate(val_loader)
            print(f"Val - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.2f}%")

            # 更新学习率
            self.scheduler.step()

            # 保存历史
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])

            # 保存最佳模型
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': best_val_acc,
                    'history': self.history
                }, save_dir / 'best_model.pth')

            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'history': self.history
                }, save_dir / f'checkpoint_epoch_{epoch + 1}.pth')

        print(f'\nTraining completed. Best validation accuracy: {best_val_acc:.2f}%')

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        print(f"Loaded checkpoint from {checkpoint_path}")
