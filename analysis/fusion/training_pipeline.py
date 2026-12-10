"""
训练和推理管道
Training and Inference Pipeline for Transformer Multimodal Fusion
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import logging

from .transformer_fusion import (
    TransformerMultimodalFusion,
    MultimodalInput,
    FusionOutput
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultimodalCollisionDataset(Dataset):
    """多模态碰撞检测数据集"""

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        temporal_len: int = 16,
        video_size: Tuple[int, int] = (224, 224)
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.temporal_len = temporal_len
        self.video_size = video_size

        # 加载数据索引
        self.samples = self._load_samples()

    def _load_samples(self) -> List[Dict]:
        """加载数据样本索引"""
        index_file = self.data_dir / f"{self.split}_index.json"
        if index_file.exists():
            with open(index_file, 'r') as f:
                return json.load(f)
        return []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            sample: {
                'video': [C, T, H, W],
                'sensor': [T, D_s],
                'env': [D_e],
                'video_mask': [T],
                'sensor_mask': [T],
                'collision_label': scalar,
                'risk_label': scalar
            }
        """
        sample_info = self.samples[idx]

        # 加载视频数据（这里简化处理，实际需要从文件加载）
        video = torch.randn(3, self.temporal_len, *self.video_size)
        video_mask = torch.ones(self.temporal_len)

        # 加载传感器数据
        sensor = torch.randn(self.temporal_len, 10)
        sensor_mask = torch.ones(self.temporal_len)

        # 加载环境数据
        env = torch.randn(8)

        # 标签
        collision_label = torch.tensor(sample_info.get('collision', 0), dtype=torch.float32)
        risk_label = torch.tensor(sample_info.get('risk_level', 0), dtype=torch.long)

        return {
            'video': video,
            'sensor': sensor,
            'env': env,
            'video_mask': video_mask,
            'sensor_mask': sensor_mask,
            'collision_label': collision_label,
            'risk_label': risk_label
        }


class FocalLoss(nn.Module):
    """Focal Loss - 处理类别不平衡"""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = nn.functional.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


class MultimodalTrainer:
    """多模态融合模型训练器"""

    def __init__(
        self,
        model: TransformerMultimodalFusion,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        save_dir: str = './checkpoints'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2
        )

        # 损失函数
        self.collision_criterion = FocalLoss(alpha=0.25, gamma=2.0)
        self.risk_criterion = nn.CrossEntropyLoss()

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_collision_loss = 0.0
        total_risk_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        for batch in pbar:
            # 准备输入
            inputs = MultimodalInput(
                video_features=batch['video'].to(self.device),
                sensor_features=batch['sensor'].to(self.device),
                env_features=batch['env'].to(self.device),
                video_mask=batch['video_mask'].to(self.device),
                sensor_mask=batch['sensor_mask'].to(self.device)
            )

            collision_labels = batch['collision_label'].to(self.device).unsqueeze(1)
            risk_labels = batch['risk_label'].to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(inputs)

            # 计算损失
            collision_loss = self.collision_criterion(outputs.collision_prob, collision_labels)
            risk_loss = self.risk_criterion(outputs.risk_level, risk_labels)
            loss = collision_loss + 0.5 * risk_loss

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            total_collision_loss += collision_loss.item()
            total_risk_loss += risk_loss.item()

            preds = (outputs.collision_prob > 0.5).float()
            correct += (preds == collision_labels).sum().item()
            total += collision_labels.size(0)

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.0 * correct / total:.2f}%'
            })

        avg_loss = total_loss / len(self.train_loader)
        avg_acc = 100.0 * correct / total

        return {
            'loss': avg_loss,
            'collision_loss': total_collision_loss / len(self.train_loader),
            'risk_loss': total_risk_loss / len(self.train_loader),
            'accuracy': avg_acc
        }

    def validate(self, epoch: int) -> Dict[str, float]:
        """验证"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
            for batch in pbar:
                inputs = MultimodalInput(
                    video_features=batch['video'].to(self.device),
                    sensor_features=batch['sensor'].to(self.device),
                    env_features=batch['env'].to(self.device),
                    video_mask=batch['video_mask'].to(self.device),
                    sensor_mask=batch['sensor_mask'].to(self.device)
                )

                collision_labels = batch['collision_label'].to(self.device).unsqueeze(1)
                risk_labels = batch['risk_label'].to(self.device)

                outputs = self.model(inputs)

                collision_loss = self.collision_criterion(outputs.collision_prob, collision_labels)
                risk_loss = self.risk_criterion(outputs.risk_level, risk_labels)
                loss = collision_loss + 0.5 * risk_loss

                total_loss += loss.item()

                preds = (outputs.collision_prob > 0.5).float()
                correct += (preds == collision_labels).sum().item()
                total += collision_labels.size(0)

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.0 * correct / total:.2f}%'
                })

        avg_loss = total_loss / len(self.val_loader)
        avg_acc = 100.0 * correct / total

        return {
            'loss': avg_loss,
            'accuracy': avg_acc
        }

    def train(self, num_epochs: int):
        """完整训练流程"""
        best_val_loss = float('inf')

        for epoch in range(1, num_epochs + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch}/{num_epochs}")
            logger.info(f"{'='*60}")

            # 训练
            train_metrics = self.train_epoch(epoch)
            logger.info(f"Train Loss: {train_metrics['loss']:.4f}, "
                       f"Accuracy: {train_metrics['accuracy']:.2f}%")

            # 验证
            val_metrics = self.validate(epoch)
            logger.info(f"Val Loss: {val_metrics['loss']:.4f}, "
                       f"Accuracy: {val_metrics['accuracy']:.2f}%")

            # 更新学习率
            self.scheduler.step()

            # 保存历史
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_acc'].append(val_metrics['accuracy'])

            # 保存最佳模型
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                self.save_checkpoint(epoch, val_metrics, is_best=True)
                logger.info(f"✓ Saved best model (val_loss: {best_val_loss:.4f})")

            # 定期保存
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, val_metrics, is_best=False)

        logger.info("\n" + "="*60)
        logger.info("Training completed!")
        logger.info(f"Best validation loss: {best_val_loss:.4f}")
        logger.info("="*60)

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'history': self.history
        }

        if is_best:
            path = self.save_dir / 'best_model.pth'
        else:
            path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'

        torch.save(checkpoint, path)


class MultimodalInference:
    """多模态融合推理引擎"""

    def __init__(
        self,
        model: TransformerMultimodalFusion,
        checkpoint_path: str,
        device: torch.device
    ):
        self.model = model.to(device)
        self.device = device

        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        logger.info(f"Loaded model from {checkpoint_path}")
        logger.info(f"Epoch: {checkpoint['epoch']}, Metrics: {checkpoint['metrics']}")

    @torch.no_grad()
    def predict(
        self,
        video: Optional[torch.Tensor] = None,
        sensor: Optional[torch.Tensor] = None,
        env: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        sensor_mask: Optional[torch.Tensor] = None
    ) -> Dict:
        """
        单样本推理

        Args:
            video: [C, T, H, W] or [B, C, T, H, W]
            sensor: [T, D] or [B, T, D]
            env: [D] or [B, D]
            video_mask: [T] or [B, T]
            sensor_mask: [T] or [B, T]

        Returns:
            results: {
                'collision_prob': float,
                'risk_level': int,
                'risk_probs': array,
                'fusion_weights': dict,
                'confidence': float
            }
        """
        # 添加batch维度
        if video is not None and video.dim() == 4:
            video = video.unsqueeze(0)
        if sensor is not None and sensor.dim() == 2:
            sensor = sensor.unsqueeze(0)
        if env is not None and env.dim() == 1:
            env = env.unsqueeze(0)
        if video_mask is not None and video_mask.dim() == 1:
            video_mask = video_mask.unsqueeze(0)
        if sensor_mask is not None and sensor_mask.dim() == 1:
            sensor_mask = sensor_mask.unsqueeze(0)

        # 准备输入
        inputs = MultimodalInput(
            video_features=video.to(self.device) if video is not None else None,
            sensor_features=sensor.to(self.device) if sensor is not None else None,
            env_features=env.to(self.device) if env is not None else None,
            video_mask=video_mask.to(self.device) if video_mask is not None else None,
            sensor_mask=sensor_mask.to(self.device) if sensor_mask is not None else None
        )

        # 推理
        outputs = self.model(inputs)

        # 处理结果
        collision_prob = outputs.collision_prob[0, 0].cpu().item()
        risk_probs = torch.softmax(outputs.risk_level[0], dim=0).cpu().numpy()
        risk_level = risk_probs.argmax()

        fusion_weights = {
            k: v[0].cpu().item() for k, v in outputs.fusion_weights.items()
        }

        # 计算置信度（基于融合权重的熵）
        weights_array = np.array(list(fusion_weights.values()))
        entropy = -np.sum(weights_array * np.log(weights_array + 1e-8))
        max_entropy = -np.log(1.0 / len(weights_array))
        confidence = 1.0 - (entropy / max_entropy)

        return {
            'collision_prob': collision_prob,
            'risk_level': int(risk_level),
            'risk_probs': risk_probs.tolist(),
            'fusion_weights': fusion_weights,
            'confidence': confidence,
            'attention_maps': {k: v[0].cpu().numpy() for k, v in outputs.attention_maps.items()}
        }

    @torch.no_grad()
    def batch_predict(
        self,
        dataloader: DataLoader
    ) -> List[Dict]:
        """批量推理"""
        results = []

        for batch in tqdm(dataloader, desc='Inference'):
            inputs = MultimodalInput(
                video_features=batch['video'].to(self.device),
                sensor_features=batch['sensor'].to(self.device),
                env_features=batch['env'].to(self.device),
                video_mask=batch['video_mask'].to(self.device),
                sensor_mask=batch['sensor_mask'].to(self.device)
            )

            outputs = self.model(inputs)

            batch_size = outputs.collision_prob.size(0)
            for i in range(batch_size):
                collision_prob = outputs.collision_prob[i, 0].cpu().item()
                risk_probs = torch.softmax(outputs.risk_level[i], dim=0).cpu().numpy()
                risk_level = risk_probs.argmax()

                fusion_weights = {
                    k: v[i].cpu().item() for k, v in outputs.fusion_weights.items()
                }

                results.append({
                    'collision_prob': collision_prob,
                    'risk_level': int(risk_level),
                    'risk_probs': risk_probs.tolist(),
                    'fusion_weights': fusion_weights
                })

        return results


if __name__ == "__main__":
    # 训练示例
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 创建模型
    model = TransformerMultimodalFusion(
        video_input_channels=3,
        sensor_input_dim=10,
        env_input_dim=8,
        d_model=256,
        num_heads=8,
        num_fusion_layers=3,
        num_risk_classes=5
    )

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 创建数据集（示例）
    # train_dataset = MultimodalCollisionDataset('./data', split='train')
    # val_dataset = MultimodalCollisionDataset('./data', split='val')
    #
    # train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    # val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)
    #
    # # 训练
    # trainer = MultimodalTrainer(
    #     model=model,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     device=device,
    #     learning_rate=1e-4
    # )
    #
    # trainer.train(num_epochs=50)

    logger.info("Training pipeline ready!")
