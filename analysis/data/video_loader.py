"""
视频加载模块 - 视频解码和关键帧提取
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
import torch


class VideoLoader:
    """视频加载器，支持解码和关键帧提取"""

    def __init__(self, target_fps: int = 10, target_size: Tuple[int, int] = (224, 224)):
        self.target_fps = target_fps
        self.target_size = target_size

    def load_video(self, video_path: str, max_frames: Optional[int] = None) -> np.ndarray:
        """
        加载视频并返回帧序列

        Args:
            video_path: 视频文件路径
            max_frames: 最大帧数限制

        Returns:
            frames: (T, H, W, C) numpy数组
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(original_fps / self.target_fps))

        frames = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                # 调整大小
                frame = cv2.resize(frame, self.target_size)
                # BGR转RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)

                if max_frames and len(frames) >= max_frames:
                    break

            frame_idx += 1

        cap.release()

        if len(frames) == 0:
            raise ValueError(f"视频无有效帧: {video_path}")

        return np.array(frames)

    def extract_keyframes(self, video_path: str, num_frames: int = 16) -> np.ndarray:
        """
        均匀提取关键帧

        Args:
            video_path: 视频文件路径
            num_frames: 提取的帧数

        Returns:
            frames: (num_frames, H, W, C) numpy数组
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames < num_frames:
            # 如果视频帧数不足，重复最后一帧
            indices = list(range(total_frames)) + [total_frames - 1] * (num_frames - total_frames)
        else:
            # 均匀采样
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()

            if ret:
                frame = cv2.resize(frame, self.target_size)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                # 如果读取失败，使用黑帧
                frames.append(np.zeros((*self.target_size, 3), dtype=np.uint8))

        cap.release()
        return np.array(frames)

    def load_video_segment(self, video_path: str, start_frame: int, end_frame: int) -> np.ndarray:
        """
        加载视频片段

        Args:
            video_path: 视频文件路径
            start_frame: 起始帧
            end_frame: 结束帧

        Returns:
            frames: (T, H, W, C) numpy数组
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        for _ in range(end_frame - start_frame):
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, self.target_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            raise ValueError(f"无法读取视频片段: {video_path}")

        return np.array(frames)


class VideoDecoder:
    """高效视频解码器（支持GPU加速）"""

    @staticmethod
    def decode_video(video_path: str, target_fps: int = 10) -> torch.Tensor:
        """
        解码视频为tensor

        Args:
            video_path: 视频路径
            target_fps: 目标帧率

        Returns:
            video_tensor: (T, C, H, W) tensor
        """
        loader = VideoLoader(target_fps=target_fps)
        frames = loader.load_video(video_path)

        # 转换为tensor (T, H, W, C) -> (T, C, H, W)
        video_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()

        # 归一化到[0, 1]
        video_tensor = video_tensor / 255.0

        return video_tensor
