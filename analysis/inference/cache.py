"""
Inference Cache
Multi-level caching for inference results
"""

import hashlib
import logging
from typing import Any, Dict, Optional
from collections import OrderedDict
import numpy as np
import pickle

logger = logging.getLogger(__name__)


class InferenceCache:
    """
    Multi-level cache for inference results
    - L1: Feature cache (frame features)
    - L2: Result cache (inference results)
    """

    def __init__(
        self,
        max_feature_cache_size: int = 1000,
        max_result_cache_size: int = 500,
        ttl: float = 60.0  # Time to live in seconds
    ):
        """
        Initialize inference cache

        Args:
            max_feature_cache_size: Maximum feature cache entries
            max_result_cache_size: Maximum result cache entries
            ttl: Time to live for cache entries (seconds)
        """
        self.max_feature_cache_size = max_feature_cache_size
        self.max_result_cache_size = max_result_cache_size
        self.ttl = ttl

        # LRU caches
        self.feature_cache: OrderedDict = OrderedDict()
        self.result_cache: OrderedDict = OrderedDict()

        # Statistics
        self.stats = {
            'feature_hits': 0,
            'feature_misses': 0,
            'result_hits': 0,
            'result_misses': 0
        }

    def generate_key(self, frame: np.ndarray) -> str:
        """
        Generate cache key from frame

        Args:
            frame: Input frame

        Returns:
            Cache key (hash)
        """
        # Use perceptual hash for similar frames
        frame_hash = hashlib.md5(frame.tobytes()).hexdigest()
        return frame_hash

    def get(self, key: str) -> Optional[Dict]:
        """
        Get cached result

        Args:
            key: Cache key

        Returns:
            Cached result or None
        """
        import time

        # Check result cache
        if key in self.result_cache:
            entry = self.result_cache[key]

            # Check TTL
            if time.time() - entry['timestamp'] < self.ttl:
                # Move to end (LRU)
                self.result_cache.move_to_end(key)
                self.stats['result_hits'] += 1
                return entry['data']
            else:
                # Expired
                del self.result_cache[key]

        self.stats['result_misses'] += 1
        return None

    def put(self, key: str, data: Dict):
        """
        Put result in cache

        Args:
            key: Cache key
            data: Result data
        """
        import time

        # Add to result cache
        self.result_cache[key] = {
            'data': data,
            'timestamp': time.time()
        }

        # Evict oldest if cache is full
        if len(self.result_cache) > self.max_result_cache_size:
            self.result_cache.popitem(last=False)

    def get_feature(self, key: str) -> Optional[np.ndarray]:
        """
        Get cached feature

        Args:
            key: Cache key

        Returns:
            Cached feature or None
        """
        import time

        if key in self.feature_cache:
            entry = self.feature_cache[key]

            # Check TTL
            if time.time() - entry['timestamp'] < self.ttl:
                self.feature_cache.move_to_end(key)
                self.stats['feature_hits'] += 1
                return entry['data']
            else:
                del self.feature_cache[key]

        self.stats['feature_misses'] += 1
        return None

    def put_feature(self, key: str, feature: np.ndarray):
        """
        Put feature in cache

        Args:
            key: Cache key
            feature: Feature data
        """
        import time

        self.feature_cache[key] = {
            'data': feature,
            'timestamp': time.time()
        }

        # Evict oldest if cache is full
        if len(self.feature_cache) > self.max_feature_cache_size:
            self.feature_cache.popitem(last=False)

    def clear(self):
        """Clear all caches"""
        self.feature_cache.clear()
        self.result_cache.clear()
        logger.info("Cache cleared")

    def get_stats(self) -> Dict:
        """Get cache statistics"""
        total_feature_requests = self.stats['feature_hits'] + self.stats['feature_misses']
        total_result_requests = self.stats['result_hits'] + self.stats['result_misses']

        feature_hit_rate = (
            self.stats['feature_hits'] / total_feature_requests
            if total_feature_requests > 0 else 0.0
        )
        result_hit_rate = (
            self.stats['result_hits'] / total_result_requests
            if total_result_requests > 0 else 0.0
        )

        return {
            'feature_cache_size': len(self.feature_cache),
            'result_cache_size': len(self.result_cache),
            'feature_hit_rate': feature_hit_rate,
            'result_hit_rate': result_hit_rate,
            **self.stats
        }
