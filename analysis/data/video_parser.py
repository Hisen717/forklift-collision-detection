"""
视频解析模块 - 解析视频文件和标注信息
"""
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2


class VideoParser:
    """视频文件解析器，从文件名和路径提取标注信息"""

    # 碰撞类型映射
    COLLISION_TYPES = {
        '直行碰撞到人': 'collision_pedestrian',
        '转弯时撞人': 'collision_pedestrian_turn',
        '货物超载导致倾覆': 'overturn_overload',
        '速度过快急转弯倾覆': 'overturn_speed',
        '失控导致碰撞': 'collision_loss_control',
        '货物超宽导致货架倾覆': 'overturn_wide_load',
        '撞击货架导致货架倾覆': 'collision_rack',
        '正常': 'normal'
    }

    def __init__(self, collision_video_dir: str, normal_video_dir: str):
        self.collision_video_dir = Path(collision_video_dir)
        self.normal_video_dir = Path(normal_video_dir)

    def parse_video_info(self, video_path: str) -> Dict:
        """解析单个视频文件信息"""
        video_path = Path(video_path)

        # 提取标签
        label, collision_type = self._extract_label(video_path)

        # 获取视频元数据
        metadata = self._get_video_metadata(str(video_path))

        return {
            'path': str(video_path),
            'filename': video_path.name,
            'label': label,  # 0: normal, 1: collision
            'collision_type': collision_type,
            'duration': metadata['duration'],
            'fps': metadata['fps'],
            'width': metadata['width'],
            'height': metadata['height'],
            'frame_count': metadata['frame_count']
        }

    def _extract_label(self, video_path: Path) -> Tuple[int, str]:
        """从路径提取标签和碰撞类型"""
        path_str = str(video_path)

        # 检查是否为正常视频
        if 'normal_videos' in path_str or '正常' in path_str:
            return 0, 'normal'

        # 解析碰撞类型
        for key, value in self.COLLISION_TYPES.items():
            if key in path_str:
                return 1, value

        # 默认为碰撞（如果在collision_videos目录下）
        if 'collision_videos' in path_str:
            return 1, 'collision_unknown'

        return 0, 'normal'

    def _get_video_metadata(self, video_path: str) -> Dict:
        """获取视频元数据"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        metadata = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': 0.0
        }

        if metadata['fps'] > 0:
            metadata['duration'] = metadata['frame_count'] / metadata['fps']

        cap.release()
        return metadata

    def scan_all_videos(self) -> List[Dict]:
        """扫描所有视频文件"""
        all_videos = []

        # 扫描碰撞视频
        if self.collision_video_dir.exists():
            for video_file in self.collision_video_dir.rglob('*.mp4'):
                try:
                    info = self.parse_video_info(str(video_file))
                    all_videos.append(info)
                except Exception as e:
                    print(f"解析视频失败 {video_file}: {e}")

            for video_file in self.collision_video_dir.rglob('*.avi'):
                try:
                    info = self.parse_video_info(str(video_file))
                    all_videos.append(info)
                except Exception as e:
                    print(f"解析视频失败 {video_file}: {e}")

        # 扫描正常视频
        if self.normal_video_dir.exists():
            for video_file in self.normal_video_dir.rglob('*.mp4'):
                try:
                    info = self.parse_video_info(str(video_file))
                    all_videos.append(info)
                except Exception as e:
                    print(f"解析视频失败 {video_file}: {e}")

            for video_file in self.normal_video_dir.rglob('*.avi'):
                try:
                    info = self.parse_video_info(str(video_file))
                    all_videos.append(info)
                except Exception as e:
                    print(f"解析视频失败 {video_file}: {e}")

        return all_videos
