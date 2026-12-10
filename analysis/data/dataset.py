"""
PyTorch数据集和数据加载器
"""
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional, Callable
import numpy as np
from pathlib import Path

from .video_loader import VideoLoader
from .augmentation import VideoAugmentation, VideoNormalization, VideoToTensor


class ForkliftVideoDataset(Dataset):
    """叉车碰撞检测视频数据集"""

    def __init__(self,
                 video_infos: List[Dict],
                 num_frames: int = 16,
                 target_size: tuple = (224, 224),
                 augmentation: Optional[Callable] = None,
                 normalize: bool = True,
                 cache_videos: bool = False):
        """
        Args:
            video_infos: 视频信息列表
            num_frames: 每个视频提取的帧数
            target_size: 目标图像尺寸
            augmentation: 数据增强函数
            normalize: 是否归一化
            cache_videos: 是否缓存视频到内存
        """
        self.video_infos = video_infos
        self.num_frames = num_frames
        self.target_size = target_size
        self.augmentation = augmentation
        self.normalize = normalize
        self.cache_videos = cache_videos

        self.video_loader = VideoLoader(target_size=target_size)
        self.normalizer = VideoNormalization() if normalize else None
        self.to_tensor = VideoToTensor()

        # 视频缓存
        self.cache = {} if cache_videos else None

    def __len__(self) -> int:
        return len(self.video_infos)

    def __getitem__(self, idx: int) -> tuple:
        """
        Returns:
            video_tensor: (C, T, H, W) tensor
            label: int
            info: dict
        """
        video_info = self.video_infos[idx]
        video_path = video_info['path']
        label = video_info['label']

        # 从缓存加载或读取视频
        if self.cache is not None and video_path in self.cache:
            frames = self.cache[video_path].copy()
        else:
            frames = self.video_loader.extract_keyframes(video_path, self.num_frames)

            if self.cache is not None:
                self.cache[video_path] = frames.copy()

        # 数据增强
        if self.augmentation is not None:
            frames = self.augmentation(frames)

        # 确保帧数一致
        if frames.shape[0] < self.num_frames:
            # 填充
            padding = np.repeat(frames[-1:], self.num_frames - frames.shape[0], axis=0)
            frames = np.concatenate([frames, padding], axis=0)
        elif frames.shape[0] > self.num_frames:
            # 截断
            frames = frames[:self.num_frames]

        # 归一化
        if self.normalizer is not None:
            frames = self.normalizer(frames)

        # 转换为tensor
        video_tensor = self.to_tensor(frames)

        return video_tensor, label, video_info

    def clear_cache(self):
        """清空缓存"""
        if self.cache is not None:
            self.cache.clear()


def create_dataloaders(train_set: List[Dict],
                       val_set: List[Dict],
                       test_set: List[Dict],
                       batch_size: int = 8,
                       num_workers: int = 4,
                       num_frames: int = 16,
                       target_size: tuple = (224, 224),
                       cache_videos: bool = False) -> tuple:
    """
    创建训练、验证、测试数据加载器

    Args:
        train_set: 训练集视频信息
        val_set: 验证集视频信息
        test_set: 测试集视频信息
        batch_size: 批次大小
        num_workers: 数据加载线程数
        num_frames: 每个视频提取的帧数
        target_size: 目标图像尺寸
        cache_videos: 是否缓存视频

    Returns:
        train_loader, val_loader, test_loader
    """
    # 训练集使用数据增强
    train_augmentation = VideoAugmentation(p=0.5)

    train_dataset = ForkliftVideoDataset(
        video_infos=train_set,
        num_frames=num_frames,
        target_size=target_size,
        augmentation=train_augmentation,
        normalize=True,
        cache_videos=cache_videos
    )

    # 验证集和测试集不使用数据增强
    val_dataset = ForkliftVideoDataset(
        video_infos=val_set,
        num_frames=num_frames,
        target_size=target_size,
        augmentation=None,
        normalize=True,
        cache_videos=cache_videos
    )

    test_dataset = ForkliftVideoDataset(
        video_infos=test_set,
        num_frames=num_frames,
        target_size=target_size,
        augmentation=None,
        normalize=True,
        cache_videos=cache_videos
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
