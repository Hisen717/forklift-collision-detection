"""
数据增强模块 - 视频数据增强
"""
import numpy as np
import cv2
import torch
from typing import Tuple, Optional
import random


class VideoAugmentation:
    """视频数据增强"""

    def __init__(self, p: float = 0.5):
        """
        Args:
            p: 应用增强的概率
        """
        self.p = p

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """
        应用随机增强

        Args:
            frames: (T, H, W, C) numpy数组

        Returns:
            augmented_frames: (T, H, W, C) numpy数组
        """
        if random.random() < self.p:
            frames = self.temporal_crop(frames)

        if random.random() < self.p:
            frames = self.speed_change(frames)

        if random.random() < self.p:
            frames = self.color_jitter(frames)

        if random.random() < self.p:
            frames = self.horizontal_flip(frames)

        return frames

    def temporal_crop(self, frames: np.ndarray, min_ratio: float = 0.7) -> np.ndarray:
        """时间裁剪 - 随机裁剪视频片段"""
        T = frames.shape[0]
        crop_length = int(T * random.uniform(min_ratio, 1.0))

        if crop_length >= T:
            return frames

        start_idx = random.randint(0, T - crop_length)
        return frames[start_idx:start_idx + crop_length]

    def speed_change(self, frames: np.ndarray, speed_range: Tuple[float, float] = (0.8, 1.2)) -> np.ndarray:
        """速度变化 - 通过帧采样改变播放速度"""
        T = frames.shape[0]
        speed = random.uniform(*speed_range)

        new_length = int(T / speed)
        if new_length < 2:
            return frames

        indices = np.linspace(0, T - 1, new_length, dtype=int)
        return frames[indices]

    def color_jitter(self, frames: np.ndarray,
                     brightness: float = 0.2,
                     contrast: float = 0.2,
                     saturation: float = 0.2,
                     hue: float = 0.1) -> np.ndarray:
        """颜色抖动"""
        frames = frames.copy()

        # 亮度调整
        if random.random() < 0.5:
            factor = random.uniform(1 - brightness, 1 + brightness)
            frames = np.clip(frames * factor, 0, 255)

        # 对比度调整
        if random.random() < 0.5:
            factor = random.uniform(1 - contrast, 1 + contrast)
            mean = frames.mean(axis=(1, 2), keepdims=True)
            frames = np.clip((frames - mean) * factor + mean, 0, 255)

        # 饱和度调整
        if random.random() < 0.5:
            factor = random.uniform(1 - saturation, 1 + saturation)
            # 转换到HSV
            frames_hsv = np.array([cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_RGB2HSV) for f in frames])
            frames_hsv[:, :, :, 1] = np.clip(frames_hsv[:, :, :, 1] * factor, 0, 255)
            frames = np.array([cv2.cvtColor(f, cv2.COLOR_HSV2RGB) for f in frames_hsv])

        return frames.astype(np.uint8)

    def horizontal_flip(self, frames: np.ndarray) -> np.ndarray:
        """水平翻转"""
        return np.flip(frames, axis=2).copy()

    def random_rotation(self, frames: np.ndarray, max_angle: float = 10) -> np.ndarray:
        """随机旋转"""
        angle = random.uniform(-max_angle, max_angle)
        T, H, W, C = frames.shape

        center = (W // 2, H // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)

        rotated_frames = []
        for frame in frames:
            rotated = cv2.warpAffine(frame, M, (W, H))
            rotated_frames.append(rotated)

        return np.array(rotated_frames)

    def random_crop(self, frames: np.ndarray, crop_ratio: float = 0.9) -> np.ndarray:
        """随机裁剪并调整回原始大小"""
        T, H, W, C = frames.shape

        crop_h = int(H * crop_ratio)
        crop_w = int(W * crop_ratio)

        top = random.randint(0, H - crop_h)
        left = random.randint(0, W - crop_w)

        cropped_frames = frames[:, top:top + crop_h, left:left + crop_w, :]

        # 调整回原始大小
        resized_frames = []
        for frame in cropped_frames:
            resized = cv2.resize(frame, (W, H))
            resized_frames.append(resized)

        return np.array(resized_frames)


class VideoNormalization:
    """视频归一化"""

    def __init__(self, mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                 std: Tuple[float, float, float] = (0.229, 0.224, 0.225)):
        self.mean = np.array(mean).reshape(1, 1, 1, 3)
        self.std = np.array(std).reshape(1, 1, 1, 3)

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """
        归一化视频帧

        Args:
            frames: (T, H, W, C) numpy数组，值范围[0, 255]

        Returns:
            normalized_frames: (T, H, W, C) numpy数组
        """
        frames = frames.astype(np.float32) / 255.0
        frames = (frames - self.mean) / self.std
        return frames


class VideoToTensor:
    """将numpy数组转换为PyTorch tensor"""

    def __call__(self, frames: np.ndarray) -> torch.Tensor:
        """
        Args:
            frames: (T, H, W, C) numpy数组

        Returns:
            tensor: (C, T, H, W) tensor
        """
        # (T, H, W, C) -> (C, T, H, W)
        tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).float()
        return tensor
