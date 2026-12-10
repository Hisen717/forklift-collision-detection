"""
训练脚本
Training Script for Temporal Causal Reasoning Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from tqdm import tqdm

from .temporal_model import TemporalCausalModel
from .causal_chain import EventClassifier


class TemporalSequenceDataset(Dataset):
    """时序序列数据集"""

    def __init__(self, data_dir: str, sequence_length: int = 100):
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.samples = self._load_samples()

    def _load_samples(self) -> List[Dict]:
        """加载样本"""
        samples = []
        # 假设数据格式：每个样本是一个包含时序特征和标签的文件
        for sample_file in self.data_dir.glob('*.npz'):
            data = np.load(sample_file)
            samples.append({
                'features': data['features'],
                'labels': data['labels'],
                'risk_score': data['risk_score'],
                'events': data.get('events', None)
            })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        features = torch.FloatTensor(sample['features'])
        risk_score = torch.FloatTensor([sample['risk_score']])

        # 填充或截断到固定长度
        if len(features) < self.sequence_length:
            padding = torch.zeros(self.sequence_length - len(features), features.shape[1])
            features = torch.cat([features, padding], dim=0)
        else:
            features = features[:self.sequence_length]

        return {
            'features': features,
            'risk_score': risk_score,
            'labels': torch.LongTensor(sample['labels']) if sample['labels'] is not None else None
        }


class TemporalCausalTrainer:
    """时序因果推理模型训练器"""

    def __init__(
        self,
        model: TemporalCausalModel,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

        # 损失函数
        self.risk_criterion = nn.BCELoss()
        self.causal_criterion = nn.BCELoss()

        # 特征提取器：将5D视频张量转换为3D特征序列
        # 输入: (batch*time, channels, height, width)
        # 输出: (batch*time, feature_dim)
        feature_dim = model.input_dim  # 使用模型的input_dim
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, feature_dim)
        ).to(device)

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_risk_loss = 0.0
        total_causal_loss = 0.0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            # 处理不同的数据格式
            if isinstance(batch, dict):
                # 字典格式
                features = batch['features'].to(self.device)
                risk_score = batch['risk_score'].to(self.device)
                labels = batch.get('labels', None)
            else:
                # 元组格式: (video, label, info)
                video, label, info = batch
                video = video.to(self.device)

                # 如果是5D视频张量，提取特征
                if video.dim() == 5:
                    # video: (batch, channels, time, height, width)
                    batch_size, channels, time_steps, height, width = video.shape

                    # 重排为 (batch, time, channels, height, width)
                    video = video.permute(0, 2, 1, 3, 4)

                    # 展平batch和time维度: (batch*time, channels, height, width)
                    video_flat = video.reshape(batch_size * time_steps, channels, height, width)

                    # 提取特征: (batch*time, feature_dim)
                    features_flat = self.feature_extractor(video_flat)

                    # 恢复形状: (batch, time, feature_dim)
                    features = features_flat.view(batch_size, time_steps, -1)
                else:
                    features = video

                # 将标签转换为风险分数 (0=正常, 1=碰撞)
                if isinstance(label, (list, tuple)):
                    label = torch.tensor(label)
                risk_score = label.float().to(self.device)
                labels = None

            # 前向传播
            outputs = self.model(features)

            # 计算损失
            risk_loss = self.risk_criterion(outputs['risk_score'].squeeze(), risk_score)

            # 如果有因果标签，计算因果损失
            if labels is not None:
                labels = labels.to(self.device)
                causal_loss = self.causal_criterion(outputs['causal_factors'], labels.float())
            else:
                causal_loss = torch.tensor(0.0).to(self.device)

            # 总损失
            loss = risk_loss + 0.5 * causal_loss

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            total_risk_loss += risk_loss.item()
            total_causal_loss += causal_loss.item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'risk': f'{risk_loss.item():.4f}'
            })

        num_batches = len(train_loader)
        return {
            'loss': total_loss / num_batches,
            'risk_loss': total_risk_loss / num_batches,
            'causal_loss': total_causal_loss / num_batches
        }

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """验证"""
        self.model.eval()
        total_loss = 0.0
        total_risk_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                # 处理不同的数据格式
                if isinstance(batch, dict):
                    # 字典格式
                    features = batch['features'].to(self.device)
                    risk_score = batch['risk_score'].to(self.device)
                else:
                    # 元组格式: (video, label, info)
                    video, label, info = batch
                    video = video.to(self.device)

                    # 如果是5D视频张量，提取特征
                    if video.dim() == 5:
                        # video: (batch, channels, time, height, width)
                        batch_size, channels, time_steps, height, width = video.shape

                        # 重排为 (batch, time, channels, height, width)
                        video = video.permute(0, 2, 1, 3, 4)

                        # 展平batch和time维度: (batch*time, channels, height, width)
                        video_flat = video.reshape(batch_size * time_steps, channels, height, width)

                        # 提取特征: (batch*time, feature_dim)
                        features_flat = self.feature_extractor(video_flat)

                        # 恢复形状: (batch, time, feature_dim)
                        features = features_flat.view(batch_size, time_steps, -1)
                    else:
                        features = video

                    if isinstance(label, (list, tuple)):
                        label = torch.tensor(label)
                    risk_score = label.float().to(self.device)

                outputs = self.model(features)
                risk_loss = self.risk_criterion(outputs['risk_score'].squeeze(), risk_score)

                total_loss += risk_loss.item()
                total_risk_loss += risk_loss.item()

        num_batches = len(val_loader)
        return {
            'loss': total_loss / num_batches,
            'risk_loss': total_risk_loss / num_batches
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        save_dir: str
    ):
        """完整训练流程"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        best_val_loss = float('inf')
        history = {'train': [], 'val': []}

        for epoch in range(1, num_epochs + 1):
            print(f'\n=== Epoch {epoch}/{num_epochs} ===')

            # 训练
            train_metrics = self.train_epoch(train_loader, epoch)
            history['train'].append(train_metrics)

            # 验证
            val_metrics = self.validate(val_loader)
            history['val'].append(val_metrics)

            print(f'Train Loss: {train_metrics["loss"]:.4f}, Val Loss: {val_metrics["loss"]:.4f}')

            # 学习率调度
            self.scheduler.step(val_metrics['loss'])

            # 保存最佳模型
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                self.save_checkpoint(save_dir / 'best_model.pth', epoch, val_metrics)
                print(f'✓ Saved best model (val_loss: {best_val_loss:.4f})')

            # 定期保存检查点
            if epoch % 10 == 0:
                self.save_checkpoint(save_dir / f'checkpoint_epoch_{epoch}.pth', epoch, val_metrics)

        # 保存训练历史
        with open(save_dir / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)

        print(f'\n✓ Training completed! Best val loss: {best_val_loss:.4f}')

    def save_checkpoint(self, path: Path, epoch: int, metrics: Dict):
        """保存检查点"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics
        }, path)

    def load_checkpoint(self, path: Path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return checkpoint['epoch'], checkpoint['metrics']


def main():
    """主训练函数"""
    # 配置
    config = {
        'input_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'num_causal_factors': 10,
        'dropout': 0.3,
        'batch_size': 32,
        'num_epochs': 100,
        'learning_rate': 1e-4,
        'sequence_length': 100
    }

    # 创建模型
    model = TemporalCausalModel(
        input_dim=config['input_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        num_causal_factors=config['num_causal_factors'],
        dropout=config['dropout']
    )

    # 创建数据集
    train_dataset = TemporalSequenceDataset(
        'data/train',
        sequence_length=config['sequence_length']
    )
    val_dataset = TemporalSequenceDataset(
        'data/val',
        sequence_length=config['sequence_length']
    )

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
    trainer = TemporalCausalTrainer(
        model,
        learning_rate=config['learning_rate']
    )

    # 训练
    trainer.train(
        train_loader,
        val_loader,
        num_epochs=config['num_epochs'],
        save_dir='checkpoints/temporal_causal'
    )


if __name__ == '__main__':
    main()
