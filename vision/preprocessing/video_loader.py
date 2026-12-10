"""
视频数据加载和预处理工具
支持多种视频格式和预训练模型的输入要求
"""

import torch
import numpy as np
from typing import Tuple, Optional, List
import cv2
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class VideoLoader:
    """视频加载器 - 支持多种采样策略"""

    def __init__(
        self,
        num_frames: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        sampling_strategy: str = 'uniform'
    ):
        """
        初始化视频加载器

        Args:
            num_frames: 采样帧数
            frame_size: 帧大小 (height, width)
            sampling_strategy: 采样策略 (uniform, random, dense)
        """
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.sampling_strategy = sampling_strategy

    def load_video(self, video_path: str) -> Optional[np.ndarray]:
        """
        加载视频文件

        Args:
            video_path: 视频文件路径

        Returns:
            视频帧数组 [frames, height, width, channels] 或 None
        """
        if not Path(video_path).exists():
            logger.error(f"视频文件不存在: {video_path}")
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"无法打开视频: {video_path}")
            return None

        # 获取视频信息
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        logger.debug(
            f"视频信息: {total_frames} 帧, {fps:.2f} FPS"
        )

        # 采样帧索引
        frame_indices = self._get_frame_indices(total_frames)

        # 读���帧
        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()

            if ret:
                # BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # 调整大小
                frame = cv2.resize(frame, self.frame_size)
                frames.append(frame)
            else:
                logger.warning(f"无法读取帧 {idx}")

        cap.release()

        if len(frames) != self.num_frames:
            logger.warning(
                f"采样帧数不足: {len(frames)}/{self.num_frames}"
            )
            # 填充或截断
            if len(frames) < self.num_frames:
                # 重复最后一帧
                while len(frames) < self.num_frames:
                    frames.append(frames[-1])
            else:
                frames = frames[:self.num_frames]

        return np.array(frames)

    def _get_frame_indices(self, total_frames: int) -> List[int]:
        """获取采样帧索引"""
        if self.sampling_strategy == 'uniform':
            # 均匀采样
            indices = np.linspace(
                0, total_frames - 1, self.num_frames, dtype=int
            )
        elif self.sampling_strategy == 'random':
            # 随机采样
            indices = np.sort(
                np.random.choice(total_frames, self.num_frames, replace=False)
            )
        elif self.sampling_strategy == 'dense':
            # 密集采样（从中间开始）
            start = max(0, (total_frames - self.num_frames) // 2)
            indices = np.arange(start, start + self.num_frames)
            indices = np.clip(indices, 0, total_frames - 1)
        else:
            raise ValueError(f"不支持的采样策略: {self.sampling_strategy}")

        return indices.tolist()


class VideoTransform:
    """视频数据转换 - 适配不同预训练模型"""

    # 不同模型的标准化参数
    NORMALIZATION = {
        'imagenet': {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        },
        'kinetics': {
            'mean': [0.45, 0.45, 0.45],
            'std': [0.225, 0.225, 0.225]
        }
    }

    def __init__(
        self,
        model_type: str = 'videomae',
        augment: bool = False
    ):
        """
        初始化转换器

        Args:
            model_type: 模型类型 (videomae, timesformer, x3d)
            augment: 是否进行数据增强
        """
        self.model_type = model_type
        self.augment = augment

        # 根据模型类型选择标准化参数
        if model_type in ['videomae', 'timesformer']:
            self.norm_params = self.NORMALIZATION['imagenet']
        else:
            self.norm_params = self.NORMALIZATION['kinetics']

    def __call__(self, video: np.ndarray) -> torch.Tensor:
        """
        转换视频数据

        Args:
            video: [frames, height, width, channels] numpy数组

        Returns:
            [channels, frames, height, width] tensor
        """
        # 数据增强
        if self.augment:
            video = self._augment(video)

        # 归一化到 [0, 1]
        video = video.astype(np.float32) / 255.0

        # 标准化
        mean = np.array(self.norm_params['mean']).reshape(1, 1, 1, 3)
        std = np.array(self.norm_params['std']).reshape(1, 1, 1, 3)
        video = (video - mean) / std

        # 转换为 tensor 并调整维度
        # [T, H, W, C] -> [C, T, H, W]
        video = torch.from_numpy(video).permute(3, 0, 1, 2)

        return video

    def _augment(self, video: np.ndarray) -> np.ndarray:
        """数据增强"""
        # 随机水平翻转
        if np.random.rand() > 0.5:
            video = np.flip(video, axis=2).copy()

        # 随机亮度调整
        if np.random.rand() > 0.5:
            brightness_factor = np.random.uniform(0.8, 1.2)
            video = np.clip(video * brightness_factor, 0, 255)

        # 随机对比度调整
        if np.random.rand() > 0.5:
            contrast_factor = np.random.uniform(0.8, 1.2)
            mean = video.mean()
            video = np.clip((video - mean) * contrast_factor + mean, 0, 255)

        return video.astype(np.uint8)


class VideoDatasetBuilder:
    """视频数据集构建器"""

    @staticmethod
    def get_config(model_type: str) -> dict:
        """
        获取不同模型���数据配置

        Args:
            model_type: 模型类型

        Returns:
            配置字典
        """
        configs = {
            'videomae': {
                'num_frames': 16,
                'frame_size': (224, 224),
                'sampling_strategy': 'uniform'
            },
            'timesformer': {
                'num_frames': 8,
                'frame_size': (224, 224),
                'sampling_strategy': 'uniform'
            },
            'x3d': {
                'num_frames': 13,
                'frame_size': (160, 160),
                'sampling_strategy': 'uniform'
            },
            'slowfast': {
                'num_frames': 32,  # fast pathway
                'frame_size': (224, 224),
                'sampling_strategy': 'uniform'
            }
        }

        if model_type not in configs:
            raise ValueError(
                f"不支持的模型类型: {model_type}. "
                f"支持: {list(configs.keys())}"
            )

        return configs[model_type]


def load_and_preprocess_video(
    video_path: str,
    model_type: str = 'videomae',
    augment: bool = False
) -> Optional[torch.Tensor]:
    """
    加载并预处理视频（便捷函数）

    Args:
        video_path: 视频路径
        model_type: 模型类型
        augment: 是否数据增强

    Returns:
        预处理后的视频 tensor 或 None

    Example:
        >>> video = load_and_preprocess_video('collision.mp4', 'videomae')
        >>> print(video.shape)  # [3, 16, 224, 224]
    """
    # 获取配置
    config = VideoDatasetBuilder.get_config(model_type)

    # 加载视频
    loader = VideoLoader(
        num_frames=config['num_frames'],
        frame_size=config['frame_size'],
        sampling_strategy=config['sampling_strategy']
    )
    video = loader.load_video(video_path)

    if video is None:
        return None

    # 转换
    transform = VideoTransform(model_type=model_type, augment=augment)
    video_tensor = transform(video)

    return video_tensor


def batch_load_videos(
    video_paths: List[str],
    model_type: str = 'videomae',
    augment: bool = False
) -> torch.Tensor:
    """
    批量加载视频

    Args:
        video_paths: 视频路径列表
        model_type: 模型类型
        augment: 是否数据增强

    Returns:
        批量视频 tensor [batch, channels, frames, height, width]
    """
    videos = []
    for path in video_paths:
        video = load_and_preprocess_video(path, model_type, augment)
        if video is not None:
            videos.append(video)

    if not videos:
        raise ValueError("没有成功加载任何视频")

    return torch.stack(videos)


# 使用 decord 的高效实现（可选）
try:
    import decord
    decord.bridge.set_bridge('torch')

    class DecordVideoLoader:
        """使用 Decord 的高效视频加载器"""

        def __init__(
            self,
            num_frames: int = 16,
            frame_size: Tuple[int, int] = (224, 224)
        ):
            self.num_frames = num_frames
            self.frame_size = frame_size

        def load_video(self, video_path: str) -> Optional[torch.Tensor]:
            """
            使用 Decord 加载视频（更快）

            Args:
                video_path: 视频路径

            Returns:
                视频 tensor [frames, height, width, channels]
            """
            try:
                vr = decord.VideoReader(video_path)
                total_frames = len(vr)

                # 均匀采样
                indices = np.linspace(
                    0, total_frames - 1, self.num_frames, dtype=int
                )

                # 批量读取帧
                frames = vr.get_batch(indices)

                # 调整大小
                if frames.shape[1:3] != self.frame_size:
                    frames = torch.nn.functional.interpolate(
                        frames.permute(0, 3, 1, 2).float(),
                        size=self.frame_size,
                        mode='bilinear',
                        align_corners=False
                    ).permute(0, 2, 3, 1).byte()

                return frames

            except Exception as e:
                logger.error(f"Decord 加载失败: {e}")
                return None

    logger.info("Decord 可用 - 将使用高效视频加载")

except ImportError:
    logger.info("Decord 未安装 - 使用 OpenCV 加载视频")
    logger.info("安装 Decord 以获得更快的视频加载: pip install decord")


if __name__ == '__main__':
    # 测试代码
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("视频加载和预处理测试")
    print("=" * 60)

    # 测试不同模型的配置
    for model_type in ['videomae', 'timesformer', 'x3d']:
        print(f"\n{model_type} 配置:")
        config = VideoDatasetBuilder.get_config(model_type)
        for key, value in config.items():
            print(f"  {key}: {value}")

    # 测试视频转换
    print("\n测试视频转换:")
    dummy_video = np.random.randint(0, 255, (16, 224, 224, 3), dtype=np.uint8)
    transform = VideoTransform(model_type='videomae', augment=False)
    video_tensor = transform(dummy_video)
    print(f"  输入形状: {dummy_video.shape}")
    print(f"  输出形状: {video_tensor.shape}")
    print(f"  数据范围: [{video_tensor.min():.2f}, {video_tensor.max():.2f}]")

    print("\n" + "=" * 60)
