"""
数据缓存模块 - 加速训练
"""
import pickle
import hashlib
from pathlib import Path
from typing import Any, Optional
import numpy as np


class VideoCache:
    """视频数据缓存管理器"""

    def __init__(self, cache_dir: str, max_cache_size_gb: float = 10.0):
        """
        Args:
            cache_dir: 缓存目录
            max_cache_size_gb: 最大缓存大小（GB）
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_size = max_cache_size_gb * 1024 * 1024 * 1024  # 转换为字节

    def _get_cache_key(self, video_path: str, num_frames: int, target_size: tuple) -> str:
        """生成缓存键"""
        key_str = f"{video_path}_{num_frames}_{target_size[0]}_{target_size[1]}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        """获取缓存文件路径"""
        return self.cache_dir / f"{cache_key}.pkl"

    def get(self, video_path: str, num_frames: int, target_size: tuple) -> Optional[np.ndarray]:
        """从缓存获取视频数据"""
        cache_key = self._get_cache_key(video_path, num_frames, target_size)
        cache_path = self._get_cache_path(cache_key)

        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"缓存读取失败: {e}")
                return None

        return None

    def set(self, video_path: str, num_frames: int, target_size: tuple, frames: np.ndarray):
        """保存视频数据到缓存"""
        # 检查缓存大小
        if self._get_cache_size() >= self.max_cache_size:
            self._cleanup_old_cache()

        cache_key = self._get_cache_key(video_path, num_frames, target_size)
        cache_path = self._get_cache_path(cache_key)

        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(frames, f)
        except Exception as e:
            print(f"缓存写入失败: {e}")

    def _get_cache_size(self) -> int:
        """获取当前缓存大小（字节）"""
        total_size = 0
        for cache_file in self.cache_dir.glob('*.pkl'):
            total_size += cache_file.stat().st_size
        return total_size

    def _cleanup_old_cache(self):
        """清理旧缓存（LRU策略）"""
        cache_files = list(self.cache_dir.glob('*.pkl'))

        # 按访问时间排序
        cache_files.sort(key=lambda x: x.stat().st_atime)

        # 删除最旧的20%缓存
        num_to_delete = max(1, len(cache_files) // 5)
        for cache_file in cache_files[:num_to_delete]:
            try:
                cache_file.unlink()
            except Exception as e:
                print(f"删除缓存失败 {cache_file}: {e}")

    def clear(self):
        """清空所有缓存"""
        for cache_file in self.cache_dir.glob('*.pkl'):
            try:
                cache_file.unlink()
            except Exception as e:
                print(f"删除缓存失败 {cache_file}: {e}")

    def get_cache_info(self) -> dict:
        """获取缓存信息"""
        cache_files = list(self.cache_dir.glob('*.pkl'))
        total_size = sum(f.stat().st_size for f in cache_files)

        return {
            'num_cached_videos': len(cache_files),
            'total_size_mb': total_size / (1024 * 1024),
            'max_size_gb': self.max_cache_size / (1024 * 1024 * 1024),
            'usage_percent': (total_size / self.max_cache_size) * 100
        }
