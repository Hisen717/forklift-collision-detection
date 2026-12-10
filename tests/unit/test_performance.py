"""
Performance Tests for Vision System
Tests inference speed, memory usage, and throughput
"""

import pytest
import numpy as np
import cv2
import time
import sys
from pathlib import Path
import psutil
import os

# Add vision module to path
vision_path = Path(__file__).parent.parent.parent / "vision"
sys.path.insert(0, str(vision_path))

from vision.models.detector import Detection
from vision.models.collision_detector import CollisionDetector


class TestPerformance:
    """Performance tests for vision system"""

    @pytest.fixture
    def mock_frame(self):
        """Create mock frame"""
        return np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def collision_detector(self):
        """Create collision detector"""
        return CollisionDetector()

    def test_collision_detection_speed(self, collision_detector):
        """Test collision detection meets <10ms requirement"""
        # Create mock detections
        detections = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0),
            Detection(1, 'person', 0.8, (300, 300, 350, 400), (325, 350), 5000, 0.0)
        ]

        # Warm up
        for _ in range(10):
            collision_detector.update(detections, 0.0)

        # Measure performance
        times = []
        for i in range(1000):
            start = time.perf_counter()
            collision_detector.update(detections, float(i) * 0.033)
            elapsed = (time.perf_counter() - start) * 1000  # Convert to ms
            times.append(elapsed)

        avg_time = np.mean(times)
        p50_time = np.percentile(times, 50)
        p95_time = np.percentile(times, 95)
        p99_time = np.percentile(times, 99)
        max_time = np.max(times)

        print(f"\nCollision Detection Performance:")
        print(f"  Average: {avg_time:.3f}ms")
        print(f"  P50: {p50_time:.3f}ms")
        print(f"  P95: {p95_time:.3f}ms")
        print(f"  P99: {p99_time:.3f}ms")
        print(f"  Max: {max_time:.3f}ms")

        # Assert performance requirements
        assert avg_time < 10.0, f"Average time {avg_time:.2f}ms exceeds 10ms"
        assert p95_time < 15.0, f"P95 time {p95_time:.2f}ms exceeds 15ms"

    def test_tracking_memory_usage(self, collision_detector):
        """Test memory usage stays reasonable with many tracks"""
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB

        # Create many tracks
        for i in range(1000):
            detections = [
                Detection(0, 'forklift', 0.9, (i % 640, i % 480, (i % 640) + 50, (i % 480) + 50),
                         ((i % 640) + 25, (i % 480) + 25), 2500, float(i) * 0.033)
            ]
            collision_detector.update(detections, float(i) * 0.033)

        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory

        print(f"\nMemory Usage:")
        print(f"  Initial: {initial_memory:.2f} MB")
        print(f"  Final: {final_memory:.2f} MB")
        print(f"  Increase: {memory_increase:.2f} MB")

        # Memory increase should be reasonable (< 100MB for 1000 tracks)
        assert memory_increase < 100.0, f"Memory increase {memory_increase:.2f}MB too high"

    def test_throughput_frames_per_second(self, collision_detector):
        """Test system can process 30+ FPS"""
        detections = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0),
            Detection(1, 'person', 0.8, (300, 300, 350, 400), (325, 350), 5000, 0.0)
        ]

        # Process frames for 1 second
        start_time = time.time()
        frame_count = 0
        target_duration = 1.0

        while (time.time() - start_time) < target_duration:
            collision_detector.update(detections, time.time())
            frame_count += 1

        actual_duration = time.time() - start_time
        fps = frame_count / actual_duration

        print(f"\nThroughput:")
        print(f"  Frames processed: {frame_count}")
        print(f"  Duration: {actual_duration:.2f}s")
        print(f"  FPS: {fps:.2f}")

        # Should process at least 30 FPS
        assert fps >= 30.0, f"FPS {fps:.2f} below 30 FPS requirement"

    def test_distance_calculation_performance(self, collision_detector):
        """Test distance calculation is fast"""
        pos1 = (100.0, 100.0)
        pos2 = (200.0, 200.0)

        # Measure performance
        times = []
        for _ in range(10000):
            start = time.perf_counter()
            collision_detector._calculate_distance(pos1, pos2)
            elapsed = (time.perf_counter() - start) * 1000000  # Convert to microseconds
            times.append(elapsed)

        avg_time = np.mean(times)
        print(f"\nDistance Calculation: {avg_time:.3f} microseconds")

        # Should be very fast (< 10 microseconds)
        assert avg_time < 10.0

    def test_batch_processing_efficiency(self, collision_detector):
        """Test batch processing is efficient"""
        # Create batch of detections
        batch_size = 100
        batches = []

        for i in range(batch_size):
            detections = [
                Detection(0, 'forklift', 0.9, (100 + i, 100, 200 + i, 200), (150 + i, 150), 10000, float(i)),
                Detection(1, 'person', 0.8, (300, 300, 350, 400), (325, 350), 5000, float(i))
            ]
            batches.append(detections)

        # Process batch
        start = time.time()
        for i, detections in enumerate(batches):
            collision_detector.update(detections, float(i) * 0.033)
        elapsed = time.time() - start

        avg_per_frame = (elapsed / batch_size) * 1000  # ms per frame

        print(f"\nBatch Processing:")
        print(f"  Total time: {elapsed*1000:.2f}ms")
        print(f"  Per frame: {avg_per_frame:.2f}ms")

        assert avg_per_frame < 10.0

    @pytest.mark.skip(reason="Requires YOLO model")
    def test_detection_inference_speed(self, mock_frame):
        """Test YOLO inference speed"""
        from vision.models.detector import ForkliftDetector

        detector = ForkliftDetector(
            model_path="models/weights/yolov8x.pt",
            device="cuda"
        )

        # Warm up
        for _ in range(10):
            detector.detect(mock_frame, 0.0)

        # Measure inference time
        times = []
        for i in range(100):
            start = time.perf_counter()
            detector.detect(mock_frame, float(i))
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        avg_time = np.mean(times)
        p95_time = np.percentile(times, 95)

        print(f"\nYOLO Inference:")
        print(f"  Average: {avg_time:.2f}ms")
        print(f"  P95: {p95_time:.2f}ms")

        assert avg_time < 10.0, f"Average inference {avg_time:.2f}ms exceeds 10ms"

    def test_concurrent_tracking_performance(self, collision_detector):
        """Test performance with many concurrent tracks"""
        # Create many objects
        num_objects = 50

        detections = []
        for i in range(num_objects):
            det = Detection(
                class_id=i % 2,
                class_name='forklift' if i % 2 == 0 else 'person',
                confidence=0.9,
                bbox=(i * 10, i * 10, i * 10 + 50, i * 10 + 50),
                center=(i * 10 + 25, i * 10 + 25),
                area=2500,
                timestamp=0.0
            )
            detections.append(det)

        # Measure update time
        times = []
        for frame_idx in range(100):
            start = time.perf_counter()
            collision_detector.update(detections, float(frame_idx) * 0.033)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        avg_time = np.mean(times)
        print(f"\nConcurrent Tracking ({num_objects} objects):")
        print(f"  Average: {avg_time:.2f}ms")

        # Should still be fast even with many objects
        assert avg_time < 20.0, f"Tracking {num_objects} objects too slow: {avg_time:.2f}ms"


class TestScalability:
    """Test system scalability"""

    def test_scaling_with_object_count(self):
        """Test performance scales with number of objects"""
        detector = CollisionDetector()

        object_counts = [1, 5, 10, 20, 50]
        results = []

        for count in object_counts:
            detections = [
                Detection(
                    class_id=i % 2,
                    class_name='forklift' if i % 2 == 0 else 'person',
                    confidence=0.9,
                    bbox=(i * 10, i * 10, i * 10 + 50, i * 10 + 50),
                    center=(i * 10 + 25, i * 10 + 25),
                    area=2500,
                    timestamp=0.0
                )
                for i in range(count)
            ]

            times = []
            for _ in range(100):
                start = time.perf_counter()
                detector.update(detections, 0.0)
                elapsed = (time.perf_counter() - start) * 1000
                times.append(elapsed)

            avg_time = np.mean(times)
            results.append((count, avg_time))

        print(f"\nScalability Test:")
        for count, avg_time in results:
            print(f"  {count} objects: {avg_time:.2f}ms")

        # Pairwise collision analysis is quadratic; allow for that growth
        # while still catching exponential or pathological behavior.
        time_10 = [t for c, t in results if c == 10][0]
        time_50 = [t for c, t in results if c == 50][0]

        assert time_50 < max(time_10 * 40, 50.0), "Performance scaling is poor"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
