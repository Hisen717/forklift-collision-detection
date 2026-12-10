"""
Performance Monitor
Monitor and analyze inference performance
"""

import time
import logging
from typing import Dict, List
from collections import deque
import numpy as np

logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """
    Monitor inference performance and identify bottlenecks
    """

    def __init__(self, window_size: int = 100):
        """
        Initialize performance monitor

        Args:
            window_size: Size of sliding window for metrics
        """
        self.window_size = window_size

        # Metrics
        self.inference_times = deque(maxlen=window_size)
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_frames = 0

        # Timestamps
        self.start_time = time.time()
        self.last_report_time = time.time()

    def record_inference(
        self,
        inference_time: float,
        from_cache: bool = False
    ):
        """
        Record inference metrics

        Args:
            inference_time: Inference time in seconds
            from_cache: Whether result was from cache
        """
        self.inference_times.append(inference_time)
        self.total_frames += 1

        if from_cache:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    def get_stats(self) -> Dict:
        """Get performance statistics"""
        if not self.inference_times:
            return {
                'avg_inference_time': 0.0,
                'min_inference_time': 0.0,
                'max_inference_time': 0.0,
                'p50_inference_time': 0.0,
                'p95_inference_time': 0.0,
                'p99_inference_time': 0.0,
                'throughput': 0.0,
                'cache_hit_rate': 0.0,
                'total_frames': 0
            }

        times = np.array(self.inference_times)
        elapsed = time.time() - self.start_time

        cache_hit_rate = (
            self.cache_hits / (self.cache_hits + self.cache_misses)
            if (self.cache_hits + self.cache_misses) > 0 else 0.0
        )

        return {
            'avg_inference_time': float(np.mean(times)),
            'min_inference_time': float(np.min(times)),
            'max_inference_time': float(np.max(times)),
            'p50_inference_time': float(np.percentile(times, 50)),
            'p95_inference_time': float(np.percentile(times, 95)),
            'p99_inference_time': float(np.percentile(times, 99)),
            'throughput': self.total_frames / elapsed if elapsed > 0 else 0.0,
            'cache_hit_rate': cache_hit_rate,
            'total_frames': self.total_frames
        }

    def print_report(self):
        """Print performance report"""
        stats = self.get_stats()

        logger.info("=" * 60)
        logger.info("Performance Report")
        logger.info("=" * 60)
        logger.info(f"Total Frames: {stats['total_frames']}")
        logger.info(f"Throughput: {stats['throughput']:.2f} fps")
        logger.info(f"Avg Inference Time: {stats['avg_inference_time']*1000:.2f} ms")
        logger.info(f"Min Inference Time: {stats['min_inference_time']*1000:.2f} ms")
        logger.info(f"Max Inference Time: {stats['max_inference_time']*1000:.2f} ms")
        logger.info(f"P50 Inference Time: {stats['p50_inference_time']*1000:.2f} ms")
        logger.info(f"P95 Inference Time: {stats['p95_inference_time']*1000:.2f} ms")
        logger.info(f"P99 Inference Time: {stats['p99_inference_time']*1000:.2f} ms")
        logger.info(f"Cache Hit Rate: {stats['cache_hit_rate']*100:.2f}%")
        logger.info("=" * 60)

    def should_report(self, interval: float = 10.0) -> bool:
        """
        Check if should print report

        Args:
            interval: Report interval in seconds

        Returns:
            True if should report
        """
        if time.time() - self.last_report_time >= interval:
            self.last_report_time = time.time()
            return True
        return False

    def identify_bottlenecks(self) -> List[str]:
        """
        Identify performance bottlenecks

        Returns:
            List of bottleneck descriptions
        """
        bottlenecks = []
        stats = self.get_stats()

        # Check inference time
        if stats['avg_inference_time'] > 0.1:  # > 100ms
            bottlenecks.append(
                f"High inference time: {stats['avg_inference_time']*1000:.2f}ms "
                "(consider model optimization or quantization)"
            )

        # Check throughput
        if stats['throughput'] < 10:  # < 10 fps
            bottlenecks.append(
                f"Low throughput: {stats['throughput']:.2f} fps "
                "(consider batch processing or async pipeline)"
            )

        # Check cache hit rate
        if stats['cache_hit_rate'] < 0.3:  # < 30%
            bottlenecks.append(
                f"Low cache hit rate: {stats['cache_hit_rate']*100:.2f}% "
                "(consider increasing cache size or TTL)"
            )

        # Check variance
        if len(self.inference_times) > 10:
            times = np.array(self.inference_times)
            cv = np.std(times) / np.mean(times)  # Coefficient of variation
            if cv > 0.5:
                bottlenecks.append(
                    f"High inference time variance (CV={cv:.2f}) "
                    "(indicates inconsistent performance)"
                )

        return bottlenecks
