"""
视频缓存管理模块
负责本地视频片段的存储、管理和清理
"""

import os
import time
import json
import hashlib
import threading
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class VideoCache:
    """视频缓存管理器"""

    def __init__(self, cache_dir: str, max_size_gb: int = 100, retention_days: int = 7):
        """
        初始化视频缓存管理器

        Args:
            cache_dir: 缓存目录路径
            max_size_gb: 最大缓存大小(GB)
            retention_days: 保留天数
        """
        self.cache_dir = Path(cache_dir)
        self.video_dir = self.cache_dir / "videos"
        self.metadata_dir = self.cache_dir / "metadata"
        self.max_size_bytes = max_size_gb * 1024 * 1024 * 1024
        self.retention_days = retention_days

        # 创建目录
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

        # 缓存索引
        self.cache_index: Dict[str, Dict] = {}
        self._load_index()

        # 清理线程
        self.cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self.cleanup_thread.start()

        logger.info(f"VideoCache initialized: {cache_dir}, max_size={max_size_gb}GB, retention={retention_days}days")

    def save_video_segment(self, camera_id: str, timestamp: float,
                          video_data: bytes, metadata: Dict) -> str:
        """
        保存视频片段

        Args:
            camera_id: 摄像头ID
            timestamp: 时间戳
            video_data: 视频数据
            metadata: 元数据(包含检测结果等)

        Returns:
            视频片段ID
        """
        # 生成唯一ID
        segment_id = self._generate_segment_id(camera_id, timestamp)

        # 保存视频文件
        video_path = self.video_dir / f"{segment_id}.mp4"
        with open(video_path, 'wb') as f:
            f.write(video_data)

        # 保存元数据
        metadata_path = self.metadata_dir / f"{segment_id}.json"
        full_metadata = {
            'segment_id': segment_id,
            'camera_id': camera_id,
            'timestamp': timestamp,
            'datetime': datetime.fromtimestamp(timestamp).isoformat(),
            'video_path': str(video_path),
            'video_size': len(video_data),
            'uploaded': False,
            'upload_attempts': 0,
            **metadata
        }

        with open(metadata_path, 'w') as f:
            json.dump(full_metadata, f, indent=2)

        # 更新索引
        self.cache_index[segment_id] = full_metadata

        logger.debug(f"Saved video segment: {segment_id}, size={len(video_data)} bytes")

        # 检查缓存大小
        self._check_cache_size()

        return segment_id

    def get_video_segment(self, segment_id: str) -> Optional[bytes]:
        """获取视频片段数据"""
        if segment_id not in self.cache_index:
            return None

        video_path = Path(self.cache_index[segment_id]['video_path'])
        if not video_path.exists():
            logger.warning(f"Video file not found: {video_path}")
            return None

        with open(video_path, 'rb') as f:
            return f.read()

    def get_metadata(self, segment_id: str) -> Optional[Dict]:
        """获取视频片段元数据"""
        return self.cache_index.get(segment_id)

    def mark_uploaded(self, segment_id: str):
        """标记视频已上传"""
        if segment_id in self.cache_index:
            self.cache_index[segment_id]['uploaded'] = True
            self.cache_index[segment_id]['upload_time'] = time.time()

            # 更新元数据文件
            metadata_path = self.metadata_dir / f"{segment_id}.json"
            with open(metadata_path, 'w') as f:
                json.dump(self.cache_index[segment_id], f, indent=2)

            logger.debug(f"Marked segment as uploaded: {segment_id}")

    def get_pending_uploads(self, limit: int = 10) -> List[str]:
        """获取待上传的视频片段ID列表"""
        pending = [
            seg_id for seg_id, meta in self.cache_index.items()
            if not meta.get('uploaded', False)
        ]

        # 按时间戳排序，优先上传旧的
        pending.sort(key=lambda x: self.cache_index[x]['timestamp'])

        return pending[:limit]

    def delete_segment(self, segment_id: str):
        """删除视频片段"""
        if segment_id not in self.cache_index:
            return

        # 删除视频文件
        video_path = Path(self.cache_index[segment_id]['video_path'])
        if video_path.exists():
            video_path.unlink()

        # 删除元数据文件
        metadata_path = self.metadata_dir / f"{segment_id}.json"
        if metadata_path.exists():
            metadata_path.unlink()

        # 从索引中移除
        del self.cache_index[segment_id]

        logger.debug(f"Deleted segment: {segment_id}")

    def get_cache_stats(self) -> Dict:
        """获取缓存统计信息"""
        total_size = sum(meta['video_size'] for meta in self.cache_index.values())
        uploaded_count = sum(1 for meta in self.cache_index.values() if meta.get('uploaded', False))
        pending_count = len(self.cache_index) - uploaded_count

        return {
            'total_segments': len(self.cache_index),
            'uploaded_segments': uploaded_count,
            'pending_segments': pending_count,
            'total_size_bytes': total_size,
            'total_size_gb': total_size / (1024 ** 3),
            'usage_percent': (total_size / self.max_size_bytes) * 100 if self.max_size_bytes > 0 else 0,
            'oldest_segment': min((meta['timestamp'] for meta in self.cache_index.values()), default=None),
            'newest_segment': max((meta['timestamp'] for meta in self.cache_index.values()), default=None)
        }

    def _generate_segment_id(self, camera_id: str, timestamp: float) -> str:
        """生成视频片段唯一ID"""
        data = f"{camera_id}_{timestamp}".encode()
        return hashlib.sha256(data).hexdigest()[:16]

    def _load_index(self):
        """从磁盘加载缓存索引"""
        for metadata_file in self.metadata_dir.glob("*.json"):
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    self.cache_index[metadata['segment_id']] = metadata
            except Exception as e:
                logger.error(f"Failed to load metadata {metadata_file}: {e}")

        logger.info(f"Loaded {len(self.cache_index)} segments from cache")

    def _check_cache_size(self):
        """检查缓存大小，超限时清理"""
        stats = self.get_cache_stats()

        if stats['total_size_bytes'] > self.max_size_bytes:
            logger.warning(f"Cache size exceeded: {stats['total_size_gb']:.2f}GB / {self.max_size_bytes / (1024**3):.2f}GB")
            self._cleanup_old_segments()

    def _cleanup_old_segments(self):
        """清理旧的视频片段"""
        # 优先删除已上传且超过保留期的
        cutoff_time = time.time() - (self.retention_days * 86400)

        segments_to_delete = []
        for seg_id, meta in self.cache_index.items():
            if meta.get('uploaded', False) and meta['timestamp'] < cutoff_time:
                segments_to_delete.append(seg_id)

        # 如果还不够，删除最旧的已上传片段
        if not segments_to_delete:
            uploaded_segments = [
                (seg_id, meta['timestamp'])
                for seg_id, meta in self.cache_index.items()
                if meta.get('uploaded', False)
            ]
            uploaded_segments.sort(key=lambda x: x[1])
            segments_to_delete = [seg_id for seg_id, _ in uploaded_segments[:10]]

        for seg_id in segments_to_delete:
            self.delete_segment(seg_id)

        logger.info(f"Cleaned up {len(segments_to_delete)} old segments")

    def _cleanup_loop(self):
        """定期清理线程"""
        while True:
            try:
                time.sleep(3600)  # 每小时检查一次

                # 清理过期片段
                self._cleanup_old_segments()

                # 检查缓存大小
                self._check_cache_size()

                # 记录统计信息
                stats = self.get_cache_stats()
                logger.info(f"Cache stats: {stats['total_segments']} segments, "
                          f"{stats['total_size_gb']:.2f}GB, "
                          f"{stats['pending_segments']} pending")

            except Exception as e:
                logger.error(f"Cleanup loop error: {e}")


class MetadataCache:
    """元数据缓存（用于检测结果等轻量级数据）"""

    def __init__(self, cache_dir: str, max_entries: int = 10000):
        """
        初始化元数据缓存

        Args:
            cache_dir: 缓存目录
            max_entries: 最大条目数
        """
        self.cache_dir = Path(cache_dir)
        self.cache_file = self.cache_dir / "metadata_cache.json"
        self.max_entries = max_entries
        self.cache: Dict = {}

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._load_cache()

    def set(self, key: str, value: Dict, ttl: Optional[int] = None):
        """设置缓存项"""
        self.cache[key] = {
            'value': value,
            'timestamp': time.time(),
            'ttl': ttl
        }

        # 限制缓存大小
        if len(self.cache) > self.max_entries:
            self._evict_oldest()

        self._save_cache()

    def get(self, key: str) -> Optional[Dict]:
        """获取缓存项"""
        if key not in self.cache:
            return None

        entry = self.cache[key]

        # 检查TTL
        if entry['ttl'] is not None:
            if time.time() - entry['timestamp'] > entry['ttl']:
                del self.cache[key]
                return None

        return entry['value']

    def delete(self, key: str):
        """删除缓存项"""
        if key in self.cache:
            del self.cache[key]
            self._save_cache()

    def clear(self):
        """清空缓存"""
        self.cache.clear()
        self._save_cache()

    def _load_cache(self):
        """从磁盘加载缓存"""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r') as f:
                    self.cache = json.load(f)
                logger.info(f"Loaded {len(self.cache)} metadata entries")
            except Exception as e:
                logger.error(f"Failed to load metadata cache: {e}")

    def _save_cache(self):
        """保存缓存到磁盘"""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f)
        except Exception as e:
            logger.error(f"Failed to save metadata cache: {e}")

    def _evict_oldest(self):
        """驱逐最旧的条目"""
        if not self.cache:
            return

        oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k]['timestamp'])
        del self.cache[oldest_key]
