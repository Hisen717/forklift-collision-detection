"""
训练脚本示例
演示如何训练双摄像头融合网络
"""
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from analysis.dual_camera import (
    DualCameraFusionNetwork,
    DualCameraTrainer,
    DualCameraDataset
)


def main():
    # 配置参数
    config = {
        'data_dir': './datasets/dual_camera',
        'save_dir': './checkpoints/dual_camera',
        'num_classes': 24,
        'batch_size': 8,
        'num_epochs': 100,
        'learning_rate': 1e-4,
        'consistency_weight': 0.1,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    # 创建数据集
    train_dataset = DualCameraDataset(
        data_dir=config['data_dir'],
        split='train',
        clip_length=16,
        img_size=(224, 224)
    )

    val_dataset = DualCameraDataset(
        data_dir=config['data_dir'],
        split='val',
        clip_length=16,
        img_size=(224, 224)
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # 创建模型
    model = DualCameraFusionNetwork(
        num_classes=config['num_classes'],
        in_channels=3,
        feature_dim=512,
        use_attention=True,
        use_weighting=True
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 创建训练器
    trainer = DualCameraTrainer(
        model=model,
        device=config['device'],
        learning_rate=config['learning_rate'],
        consistency_weight=config['consistency_weight']
    )

    # 开始训练
    print("Starting training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['num_epochs'],
        save_dir=config['save_dir']
    )

    print("Training completed!")


if __name__ == '__main__':
    main()
