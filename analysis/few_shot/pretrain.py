"""
自监督预训练脚本
使用对比学习进行预训练
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import argparse
import os
from typing import Dict, Optional
import json
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from few_shot.contrastive_learning import SimCLRFramework, MoCoV3Framework, MultiModalEncoder
from few_shot.data_augmentation import MultiModalAugmentation


class MultiModalDataset(Dataset):
    """多模态数据集"""

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        augmentation: Optional[MultiModalAugmentation] = None
    ):
        self.data_dir = data_dir
        self.split = split
        self.augmentation = augmentation

        # 加载数据索引
        index_file = os.path.join(data_dir, f'{split}_index.json')
        with open(index_file, 'r') as f:
            self.data_index = json.load(f)

    def __len__(self):
        return len(self.data_index)

    def __getitem__(self, idx):
        item = self.data_index[idx]

        # 加载数据（这里使用随机数据模拟）
        video = torch.randn(2048)
        imu = torch.randn(100, 3)
        audio = torch.randn(512)

        # 如果有增强，创建两个视图
        if self.augmentation is not None:
            view1, view2 = self.augmentation.create_contrastive_pair(
                video.unsqueeze(0),
                imu.unsqueeze(0),
                audio.unsqueeze(0)
            )
            return view1, view2

        return {
            'video': video,
            'imu': imu,
            'audio': audio
        }


def train_simclr(
    model: SimCLRFramework,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int
) -> Dict[str, float]:
    """训练SimCLR一个epoch"""
    model.train()

    total_loss = 0.0
    total_temporal_loss = 0.0
    n_batches = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')

    for batch_idx, (view1, view2) in enumerate(pbar):
        # 移动到设备
        view1 = {k: v.squeeze(1).to(device) if v.dim() > 2 else v.to(device)
                 for k, v in view1.items() if k != 'labels'}
        view2 = {k: v.squeeze(1).to(device) if v.dim() > 2 else v.to(device)
                 for k, v in view2.items() if k != 'labels'}

        # 前向传播
        optimizer.zero_grad()

        # 提取时序特征（如果有）
        temporal_x1 = view1.pop('imu', None)
        temporal_x2 = view2.pop('imu', None)

        if temporal_x1 is not None and temporal_x1.dim() == 2:
            temporal_x1 = temporal_x1.unsqueeze(1)
        if temporal_x2 is not None and temporal_x2.dim() == 2:
            temporal_x2 = temporal_x2.unsqueeze(1)

        outputs = model(view1, view2, temporal_x1, temporal_x2)

        loss = outputs['total_loss']

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += outputs['loss'].item()
        if 'temporal_loss' in outputs:
            total_temporal_loss += outputs['temporal_loss'].item()
        n_batches += 1

        # 更新进度条
        pbar.set_postfix({
            'loss': total_loss / n_batches,
            'temporal_loss': total_temporal_loss / n_batches if total_temporal_loss > 0 else 0
        })

    return {
        'loss': total_loss / n_batches,
        'temporal_loss': total_temporal_loss / n_batches if total_temporal_loss > 0 else 0
    }


def train_moco(
    model: MoCoV3Framework,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int
) -> Dict[str, float]:
    """训练MoCo v3一个epoch"""
    model.train()

    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')

    for batch_idx, (view1, view2) in enumerate(pbar):
        # 移动到设备
        view1 = {k: v.squeeze(1).to(device) if v.dim() > 2 else v.to(device)
                 for k, v in view1.items() if k != 'labels'}
        view2 = {k: v.squeeze(1).to(device) if v.dim() > 2 else v.to(device)
                 for k, v in view2.items() if k != 'labels'}

        # 移除时序特征（MoCo不使用）
        view1.pop('imu', None)
        view2.pop('imu', None)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(view1, view2)
        loss = outputs['loss']

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item()
        n_batches += 1

        pbar.set_postfix({'loss': total_loss / n_batches})

    return {'loss': total_loss / n_batches}


def main():
    parser = argparse.ArgumentParser(description='Self-Supervised Pretraining')
    parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    parser.add_argument('--output_dir', type=str, default='./pretrained_models', help='输出目录')
    parser.add_argument('--framework', type=str, default='simclr', choices=['simclr', 'moco'], help='对比学习框架')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--temperature', type=float, default=0.07, help='温度参数')
    parser.add_argument('--projection_dim', type=int, default=128, help='投影维度')
    parser.add_argument('--use_temporal', action='store_true', help='使用时序对比学习')
    parser.add_argument('--device', type=str, default='cuda', help='设备')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 创建编码器
    encoder = MultiModalEncoder(
        video_dim=2048,
        imu_dim=3,
        audio_dim=512,
        hidden_dim=1024,
        output_dim=512
    )

    # 创建对比学习框架
    if args.framework == 'simclr':
        model = SimCLRFramework(
            encoder,
            projection_dim=args.projection_dim,
            temperature=args.temperature,
            use_temporal=args.use_temporal
        )
    else:
        model = MoCoV3Framework(
            encoder,
            projection_dim=args.projection_dim,
            temperature=args.temperature
        )

    model = model.to(device)

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    # 数据增强
    augmentation = MultiModalAugmentation(
        modality_dropout_prob=0.3
    )

    # 数据加载器
    train_dataset = MultiModalDataset(
        args.data_dir,
        split='train',
        augmentation=augmentation
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    # 训练循环
    print(f"\nStarting {args.framework.upper()} pretraining...")
    print(f"Total epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")

    best_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        # 训练
        if args.framework == 'simclr':
            metrics = train_simclr(model, train_loader, optimizer, device, epoch)
        else:
            metrics = train_moco(model, train_loader, optimizer, device, epoch)

        # 更新学习率
        scheduler.step()

        # 打印统计
        print(f"\nEpoch {epoch}/{args.epochs}")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")

        # 保存检查点
        if metrics['loss'] < best_loss:
            best_loss = metrics['loss']
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'args': vars(args)
            }
            checkpoint_path = os.path.join(args.output_dir, f'{args.framework}_best.pth')
            torch.save(checkpoint, checkpoint_path)
            print(f"  Saved best model to {checkpoint_path}")

        # 定期保存
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(args.output_dir, f'{args.framework}_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': metrics['loss'],
                'args': vars(args)
            }, checkpoint_path)

    print("\nPretraining completed!")
    print(f"Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
