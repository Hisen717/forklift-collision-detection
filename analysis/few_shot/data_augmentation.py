"""
数据增强策略
支持时间扰动、空间变换和模态dropout
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, List
import random


class TemporalAugmentation:
    """时序数据增强"""

    def __init__(
        self,
        jitter_sigma: float = 0.03,
        scaling_sigma: float = 0.1,
        rotation_angle: float = 10.0,
        time_warp_sigma: float = 0.2,
        window_slice_ratio: float = 0.9
    ):
        """
        Args:
            jitter_sigma: 抖动噪声标准差
            scaling_sigma: 缩放因子标准差
            rotation_angle: 旋转角度范围（度）
            time_warp_sigma: 时间扭曲强度
            window_slice_ratio: 窗口切片保留比例
        """
        self.jitter_sigma = jitter_sigma
        self.scaling_sigma = scaling_sigma
        self.rotation_angle = rotation_angle
        self.time_warp_sigma = time_warp_sigma
        self.window_slice_ratio = window_slice_ratio

    def jitter(self, x: torch.Tensor) -> torch.Tensor:
        """添加随机抖动噪声"""
        noise = torch.randn_like(x) * self.jitter_sigma
        return x + noise

    def scaling(self, x: torch.Tensor) -> torch.Tensor:
        """随机缩放"""
        scale = torch.randn(x.size(0), 1, x.size(2), device=x.device) * self.scaling_sigma + 1.0
        return x * scale

    def rotation(self, x: torch.Tensor) -> torch.Tensor:
        """
        旋转（适用于3轴传感器数据）
        假设x的最后一维是3（x, y, z轴）
        """
        if x.size(-1) != 3:
            return x

        batch_size, seq_len, _ = x.shape

        # 随机旋转角度
        angles = (torch.rand(batch_size, device=x.device) - 0.5) * 2 * np.radians(self.rotation_angle)

        # 绕z轴旋转矩阵
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)

        rotation_matrices = torch.zeros(batch_size, 3, 3, device=x.device)
        rotation_matrices[:, 0, 0] = cos_a
        rotation_matrices[:, 0, 1] = -sin_a
        rotation_matrices[:, 1, 0] = sin_a
        rotation_matrices[:, 1, 1] = cos_a
        rotation_matrices[:, 2, 2] = 1.0

        # 应用旋转
        x_rotated = torch.bmm(
            x.view(batch_size * seq_len, 1, 3),
            rotation_matrices.repeat_interleave(seq_len, dim=0)
        ).view(batch_size, seq_len, 3)

        return x_rotated

    def time_warp(self, x: torch.Tensor) -> torch.Tensor:
        """时间扭曲：非线性时间轴变换"""
        batch_size, seq_len, feature_dim = x.shape

        # 生成扭曲的时间索引
        orig_steps = torch.arange(seq_len, dtype=torch.float32, device=x.device)

        # 随机扭曲点
        warp_steps = torch.linspace(0, seq_len - 1, 5, device=x.device)
        warp_offsets = (torch.randn(5, device=x.device) * self.time_warp_sigma * seq_len).clamp(-seq_len * 0.3, seq_len * 0.3)

        # 插值生成新的时间索引
        warped_steps = torch.zeros_like(orig_steps)
        for i in range(len(warp_steps) - 1):
            start_idx = int(warp_steps[i])
            end_idx = int(warp_steps[i + 1])
            if start_idx < end_idx:
                segment = orig_steps[start_idx:end_idx]
                offset_interp = torch.linspace(
                    warp_offsets[i],
                    warp_offsets[i + 1],
                    end_idx - start_idx,
                    device=x.device
                )
                warped_steps[start_idx:end_idx] = segment + offset_interp

        warped_steps = warped_steps.clamp(0, seq_len - 1)

        # 重采样
        x_warped = torch.zeros_like(x)
        for b in range(batch_size):
            for t in range(seq_len):
                idx = int(warped_steps[t])
                x_warped[b, t] = x[b, idx]

        return x_warped

    def window_slice(self, x: torch.Tensor) -> torch.Tensor:
        """窗口切片：随机选择时间窗口"""
        batch_size, seq_len, feature_dim = x.shape
        slice_len = int(seq_len * self.window_slice_ratio)

        x_sliced = torch.zeros(batch_size, seq_len, feature_dim, device=x.device)

        for b in range(batch_size):
            start_idx = random.randint(0, seq_len - slice_len)
            x_sliced[b, :slice_len] = x[b, start_idx:start_idx + slice_len]

        return x_sliced

    def __call__(self, x: torch.Tensor, augmentation_types: Optional[List[str]] = None) -> torch.Tensor:
        """
        应用随机增强

        Args:
            x: (B, T, D) 时序数据
            augmentation_types: 要应用的增强类型列表，如果为None则随机选择
        """
        if augmentation_types is None:
            augmentation_types = random.sample(
                ['jitter', 'scaling', 'rotation', 'time_warp', 'window_slice'],
                k=random.randint(1, 3)
            )

        x_aug = x.clone()

        for aug_type in augmentation_types:
            if aug_type == 'jitter':
                x_aug = self.jitter(x_aug)
            elif aug_type == 'scaling':
                x_aug = self.scaling(x_aug)
            elif aug_type == 'rotation':
                x_aug = self.rotation(x_aug)
            elif aug_type == 'time_warp':
                x_aug = self.time_warp(x_aug)
            elif aug_type == 'window_slice':
                x_aug = self.window_slice(x_aug)

        return x_aug


class SpatialAugmentation:
    """空间数据增强（用于视频特征）"""

    def __init__(
        self,
        dropout_prob: float = 0.1,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 1.0
    ):
        self.dropout_prob = dropout_prob
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha

    def feature_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """特征dropout"""
        mask = torch.rand_like(x) > self.dropout_prob
        return x * mask / (1 - self.dropout_prob)

    def mixup(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Mixup增强"""
        batch_size = x.size(0)

        # 采样lambda
        lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)

        # 随机打乱索引
        index = torch.randperm(batch_size, device=x.device)

        # 混合
        mixed_x = lam * x + (1 - lam) * x[index]

        if labels is not None:
            mixed_labels = lam * labels + (1 - lam) * labels[index]
            return mixed_x, mixed_labels

        return mixed_x, None

    def cutmix(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """CutMix增强（适用于空间特征）"""
        batch_size = x.size(0)

        # 采样lambda
        lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)

        # 随机打乱索引
        index = torch.randperm(batch_size, device=x.device)

        # 创建mask
        mask = torch.rand_like(x) < lam

        # 混合
        mixed_x = torch.where(mask, x, x[index])

        if labels is not None:
            mixed_labels = lam * labels + (1 - lam) * labels[index]
            return mixed_x, mixed_labels

        return mixed_x, None

    def __call__(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        augmentation_type: Optional[str] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """应用空间增强"""
        if augmentation_type is None:
            augmentation_type = random.choice(['dropout', 'mixup', 'cutmix', 'none'])

        if augmentation_type == 'dropout':
            return self.feature_dropout(x), labels
        elif augmentation_type == 'mixup':
            return self.mixup(x, labels)
        elif augmentation_type == 'cutmix':
            return self.cutmix(x, labels)
        else:
            return x, labels


class ModalityDropout:
    """模态dropout：随机丢弃某些模态"""

    def __init__(
        self,
        dropout_prob: float = 0.3,
        min_modalities: int = 1
    ):
        """
        Args:
            dropout_prob: 每个模态被dropout的概率
            min_modalities: 至少保留的模态数
        """
        self.dropout_prob = dropout_prob
        self.min_modalities = min_modalities

    def __call__(
        self,
        video: torch.Tensor,
        imu: torch.Tensor,
        audio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        随机dropout模态

        Returns:
            video, imu, audio, mask
            mask: (B, 3) 模态可用性掩码
        """
        batch_size = video.size(0)
        mask = torch.ones(batch_size, 3, device=video.device)

        # 随机dropout
        for i in range(batch_size):
            available_modalities = [0, 1, 2]
            n_dropout = 0

            for mod_idx in available_modalities:
                if random.random() < self.dropout_prob:
                    if len(available_modalities) - n_dropout > self.min_modalities:
                        mask[i, mod_idx] = 0
                        n_dropout += 1

        # 应用mask
        video_masked = video * mask[:, 0:1]
        imu_masked = imu * mask[:, 1:2]
        audio_masked = audio * mask[:, 2:3]

        return video_masked, imu_masked, audio_masked, mask


class MultiModalAugmentation:
    """多模态数据增强统一接口"""

    def __init__(
        self,
        temporal_aug_config: Optional[Dict] = None,
        spatial_aug_config: Optional[Dict] = None,
        modality_dropout_prob: float = 0.3
    ):
        # 时序增强
        temporal_config = temporal_aug_config or {}
        self.temporal_aug = TemporalAugmentation(**temporal_config)

        # 空间增强
        spatial_config = spatial_aug_config or {}
        self.spatial_aug = SpatialAugmentation(**spatial_config)

        # 模态dropout
        self.modality_dropout = ModalityDropout(dropout_prob=modality_dropout_prob)

    def __call__(
        self,
        video: torch.Tensor,
        imu: torch.Tensor,
        audio: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        apply_temporal: bool = True,
        apply_spatial: bool = True,
        apply_modality_dropout: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        应用多模态增强

        Args:
            video: (B, D_video) 视频特征
            imu: (B, T, D_imu) IMU时序数据
            audio: (B, D_audio) 音频特征
            labels: (B,) 标签

        Returns:
            增强后的数据字典
        """
        # 时序增强（IMU）
        if apply_temporal:
            imu = self.temporal_aug(imu)

        # 空间增强（视频和音频）
        if apply_spatial:
            video, labels = self.spatial_aug(video, labels)
            audio, _ = self.spatial_aug(audio, None)

        # 模态dropout
        modality_mask = None
        if apply_modality_dropout:
            video, imu, audio, modality_mask = self.modality_dropout(video, imu, audio)

        result = {
            'video': video,
            'imu': imu,
            'audio': audio,
            'modality_mask': modality_mask
        }

        if labels is not None:
            result['labels'] = labels

        return result

    def create_contrastive_pair(
        self,
        video: torch.Tensor,
        imu: torch.Tensor,
        audio: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        创建对比学习的正样本对

        Returns:
            view1, view2: 两个不同的增强视图
        """
        # 第一个视图
        view1 = self(
            video.clone(),
            imu.clone(),
            audio.clone(),
            apply_temporal=True,
            apply_spatial=True,
            apply_modality_dropout=True
        )

        # 第二个视图（不同的增强）
        view2 = self(
            video.clone(),
            imu.clone(),
            audio.clone(),
            apply_temporal=True,
            apply_spatial=True,
            apply_modality_dropout=True
        )

        return view1, view2


if __name__ == "__main__":
    print("Testing Data Augmentation...")

    # 测试时序增强
    print("\nTesting Temporal Augmentation...")
    temporal_aug = TemporalAugmentation()
    imu_data = torch.randn(8, 100, 3)  # (B, T, 3)

    imu_jittered = temporal_aug.jitter(imu_data)
    print(f"Jittered shape: {imu_jittered.shape}")

    imu_scaled = temporal_aug.scaling(imu_data)
    print(f"Scaled shape: {imu_scaled.shape}")

    imu_rotated = temporal_aug.rotation(imu_data)
    print(f"Rotated shape: {imu_rotated.shape}")

    # 测试空间增强
    print("\nTesting Spatial Augmentation...")
    spatial_aug = SpatialAugmentation()
    video_data = torch.randn(8, 2048)
    labels = torch.randint(0, 5, (8,))

    video_mixed, labels_mixed = spatial_aug.mixup(video_data, labels)
    print(f"Mixup shape: {video_mixed.shape}")

    # 测试模态dropout
    print("\nTesting Modality Dropout...")
    modality_dropout = ModalityDropout(dropout_prob=0.3)
    video = torch.randn(8, 2048)
    imu = torch.randn(8, 100, 3)
    audio = torch.randn(8, 512)

    video_m, imu_m, audio_m, mask = modality_dropout(video, imu, audio)
    print(f"Modality mask:\n{mask}")

    # 测试多模态增强
    print("\nTesting MultiModal Augmentation...")
    multi_aug = MultiModalAugmentation()

    result = multi_aug(video, imu, audio, labels)
    print(f"Augmented video shape: {result['video'].shape}")
    print(f"Augmented imu shape: {result['imu'].shape}")
    print(f"Augmented audio shape: {result['audio'].shape}")

    # 测试对比学习样本对
    view1, view2 = multi_aug.create_contrastive_pair(video, imu, audio)
    print(f"View1 video shape: {view1['video'].shape}")
    print(f"View2 video shape: {view2['video'].shape}")

    print("\nAll tests passed!")
