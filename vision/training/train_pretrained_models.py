"""
预训练视频模型微调训练脚本
支持 VideoMAE, TimeSformer, X3D 等模型的迁移学习
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np

from vision.models.pretrained_video_models import (
    create_collision_model,
    COLLISION_CLASSES
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CollisionVideoDataset(Dataset):
    """碰撞视频数据集"""

    def __init__(
        self,
        video_paths: List[str],
        labels: List[int],
        transform=None,
        num_frames: int = 16
    ):
        self.video_paths = video_paths
        self.labels = labels
        self.transform = transform
        self.num_frames = num_frames

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        # 这里需要实现视频加载逻辑
        # 简化示例，实际需要使用 decord 或 opencv 加载视频
        video_path = self.video_paths[idx]
        label = self.labels[idx]

        # TODO: 实现视频加载
        # video = load_video(video_path, num_frames=self.num_frames)
        # if self.transform:
        #     video = self.transform(video)

        # 占位符
        video = torch.randn(3, self.num_frames, 224, 224)

        return video, label


class VideoCollisionTrainer:
    """视频碰撞检测模型训练器"""

    def __init__(
        self,
        model_type: str = 'videomae',
        num_classes: int = 6,
        device: str = 'cuda',
        output_dir: str = './checkpoints',
        **model_kwargs
    ):
        """
        初始化训练器

        Args:
            model_type: 模型类型 (videomae, timesformer, x3d)
            num_classes: 分类数量
            device: 训练设备
            output_dir: 模型保存目录
            **model_kwargs: 模型额外参数
        """
        self.model_type = model_type
        self.num_classes = num_classes
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 创建模型
        logger.info(f"创建 {model_type} 模型...")
        self.model = create_collision_model(
            model_type=model_type,
            num_classes=num_classes,
            pretrained=True,
            **model_kwargs
        )
        self.model.to(device)

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 10,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        save_best: bool = True
    ):
        """
        训练模型

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 训练轮数
            learning_rate: 学习率
            weight_decay: 权重衰减
            save_best: 是否保存最佳模型
        """
        # 定义损失函数
        criterion = nn.CrossEntropyLoss()

        # 定义优化器 - 对backbone和分类头使用不同学习率
        if hasattr(self.model, 'backbone') and hasattr(self.model, 'classifier'):
            optimizer = optim.AdamW([
                {'params': self.model.backbone.parameters(), 'lr': learning_rate * 0.1},
                {'params': self.model.classifier.parameters(), 'lr': learning_rate}
            ], weight_decay=weight_decay)
        else:
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )

        # 学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs
        )

        best_val_acc = 0.0

        logger.info("开始训练...")
        for epoch in range(num_epochs):
            # 训练阶段
            train_loss, train_acc = self._train_epoch(
                train_loader, criterion, optimizer
            )

            # 验证阶段
            val_loss, val_acc = self._validate(val_loader, criterion)

            # 更新学习率
            scheduler.step()

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # 打印进度
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
            )

            # 保存最佳模型
            if save_best and val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_checkpoint(
                    epoch=epoch,
                    val_acc=val_acc,
                    filename='best_model.pth'
                )
                logger.info(f"保存最佳模型 (Val Acc: {val_acc:.2f}%)")

        # 保存最终模型
        self.save_checkpoint(
            epoch=num_epochs,
            val_acc=val_acc,
            filename='final_model.pth'
        )

        # 保存训练历史
        self._save_history()

        logger.info(f"训练完成! 最佳验证准确率: {best_val_acc:.2f}%")

    def _train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer
    ) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')
        for videos, labels in pbar:
            videos = videos.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            optimizer.zero_grad()
            outputs = self.model(videos)
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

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

        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def _validate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """验证模型"""
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for videos, labels in tqdm(val_loader, desc='Validation'):
                videos = videos.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(videos)
                loss = criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def save_checkpoint(
        self,
        epoch: int,
        val_acc: float,
        filename: str = 'checkpoint.pth'
    ):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_type': self.model_type,
            'model_state_dict': self.model.state_dict(),
            'val_acc': val_acc,
            'num_classes': self.num_classes,
            'history': self.history
        }

        save_path = self.output_dir / filename
        torch.save(checkpoint, save_path)
        logger.info(f"模型已保存到: {save_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """加载模型检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint.get('history', self.history)

        logger.info(
            f"模型已加载 (Epoch: {checkpoint['epoch']}, "
            f"Val Acc: {checkpoint['val_acc']:.2f}%)"
        )

    def _save_history(self):
        """保存训练历史"""
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"训练历史已保存到: {history_path}")

    def evaluate(
        self,
        test_loader: DataLoader
    ) -> Dict[str, float]:
        """评估模型"""
        self.model.eval()

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for videos, labels in tqdm(test_loader, desc='Testing'):
                videos = videos.to(self.device)
                outputs = self.model(videos)
                _, predicted = outputs.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        # 计算指标
        accuracy = 100. * (all_preds == all_labels).sum() / len(all_labels)

        # 每类准确率
        class_acc = {}
        for i, class_name in enumerate(COLLISION_CLASSES):
            mask = all_labels == i
            if mask.sum() > 0:
                class_acc[class_name] = 100. * (
                    all_preds[mask] == all_labels[mask]
                ).sum() / mask.sum()

        results = {
            'overall_accuracy': accuracy,
            'class_accuracy': class_acc
        }

        logger.info(f"测试准��率: {accuracy:.2f}%")
        for class_name, acc in class_acc.items():
            logger.info(f"  {class_name}: {acc:.2f}%")

        return results


def main():
    """主函数 - 训练示例"""

    # 配置
    config = {
        'model_type': 'videomae',  # 可选: videomae, timesformer, x3d
        'num_classes': 6,
        'batch_size': 4,
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'output_dir': './checkpoints/videomae'
    }

    logger.info("训练配置:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    # 创建数据集 (示例)
    # 实际使用时需要准备真实的视频数据
    train_videos = ['video1.mp4', 'video2.mp4'] * 50  # 示例
    train_labels = [0, 1] * 50
    val_videos = ['video3.mp4', 'video4.mp4'] * 20
    val_labels = [2, 3] * 20

    train_dataset = CollisionVideoDataset(train_videos, train_labels)
    val_dataset = CollisionVideoDataset(val_videos, val_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4
    )

    # 创建训练器
    trainer = VideoCollisionTrainer(
        model_type=config['model_type'],
        num_classes=config['num_classes'],
        device=config['device'],
        output_dir=config['output_dir']
    )

    # 开始训练
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate']
    )


if __name__ == '__main__':
    main()
