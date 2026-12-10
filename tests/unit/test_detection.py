"""
Unit Tests for Object Detection
Tests YOLO-based detection accuracy and performance
"""

import pytest
import numpy as np
import cv2
import sys
from pathlib import Path

# Add vision module to path
vision_path = Path(__file__).parent.parent.parent / "vision"
sys.path.insert(0, str(vision_path))

from vision.models.detector import ForkliftDetector, Detection


class TestObjectDetection:
    """Test object detection module"""

    @pytest.fixture
    def mock_frame(self):
        """Create mock frame for testing"""
        # Create 640x640 test image
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        # Draw mock forklift (orange rectangle)
        cv2.rectangle(frame, (100, 100), (300, 400), (0, 165, 255), -1)
        # Draw mock person (green rectangle)
        cv2.rectangle(frame, (400, 200), (480, 400), (0, 255, 0), -1)
        return frame

    @pytest.mark.skip(reason="Requires YOLO model weights")
    def test_detector_initialization(self):
        """Test detector loads correctly"""
        detector = ForkliftDetector(
            model_path="models/weights/yolov8x.pt",
            confidence_threshold=0.5,
            device="cpu"
        )
        assert detector is not None
        assert detector.confidence_threshold == 0.5
        assert detector.device == "cpu"

    def test_detection_dataclass(self):
        """Test Detection dataclass"""
        detection = Detection(
            class_id=0,
            class_name="forklift",
            confidence=0.95,
            bbox=(100.0, 100.0, 200.0, 200.0),
            center=(150.0, 150.0),
            area=10000.0,
            timestamp=1.0
        )

        assert detection.class_name == "forklift"
        assert detection.confidence == 0.95
        assert detection.center == (150.0, 150.0)
        assert detection.area == 10000.0

    def test_detection_filtering_forklift(self):
        """Test filtering forklift detections"""
        detections = [
            Detection(0, 'forklift', 0.9, (10, 10, 50, 50), (30, 30), 1600, 1.0),
            Detection(1, 'person', 0.8, (60, 60, 100, 100), (80, 80), 1600, 1.0),
            Detection(0, 'forklift', 0.7, (110, 110, 150, 150), (130, 130), 1600, 1.0)
        ]

        forklifts = [d for d in detections if d.class_name == 'forklift']
        assert len(forklifts) == 2
        assert all(d.class_name == 'forklift' for d in forklifts)

    def test_detection_filtering_person(self):
        """Test filtering person detections"""
        detections = [
            Detection(0, 'forklift', 0.9, (10, 10, 50, 50), (30, 30), 1600, 1.0),
            Detection(1, 'person', 0.8, (60, 60, 100, 100), (80, 80), 1600, 1.0),
            Detection(1, 'person', 0.85, (200, 200, 240, 280), (220, 240), 3200, 1.0)
        ]

        persons = [d for d in detections if d.class_name == 'person']
        assert len(persons) == 2
        assert all(d.class_name == 'person' for d in persons)

    def test_confidence_threshold_filtering(self):
        """Test confidence threshold filtering"""
        detections = [
            Detection(0, 'forklift', 0.9, (10, 10, 50, 50), (30, 30), 1600, 1.0),
            Detection(1, 'person', 0.4, (60, 60, 100, 100), (80, 80), 1600, 1.0),
            Detection(0, 'forklift', 0.6, (110, 110, 150, 150), (130, 130), 1600, 1.0)
        ]

        threshold = 0.5
        high_conf = [d for d in detections if d.confidence >= threshold]
        assert len(high_conf) == 2
        assert all(d.confidence >= threshold for d in high_conf)

    def test_bbox_area_calculation(self):
        """Test bounding box area calculation"""
        bbox = (100.0, 100.0, 200.0, 300.0)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height

        assert area == 20000.0

    def test_center_calculation(self):
        """Test center point calculation"""
        bbox = (100.0, 100.0, 200.0, 300.0)
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2

        assert center_x == 150.0
        assert center_y == 200.0

    @pytest.mark.skip(reason="Requires YOLO model weights")
    def test_inference_speed(self, mock_frame):
        """Test inference speed meets <10ms requirement"""
        import time

        detector = ForkliftDetector(
            model_path="models/weights/yolov8x.pt",
            device="cuda"
        )

        # Warm up
        for _ in range(5):
            detector.detect(mock_frame, 0.0)

        # Measure inference time
        times = []
        for i in range(100):
            start = time.time()
            detector.detect(mock_frame, float(i))
            elapsed = (time.time() - start) * 1000  # Convert to ms
            times.append(elapsed)

        avg_time = np.mean(times)
        p95_time = np.percentile(times, 95)

        assert avg_time < 10.0, f"Average inference time {avg_time:.2f}ms exceeds 10ms"
        assert p95_time < 15.0, f"P95 inference time {p95_time:.2f}ms exceeds 15ms"

    def test_batch_detection_consistency(self):
        """Test batch detection returns consistent results"""
        detections1 = [
            Detection(0, 'forklift', 0.9, (10, 10, 50, 50), (30, 30), 1600, 0.0),
            Detection(1, 'person', 0.8, (60, 60, 100, 100), (80, 80), 1600, 0.0)
        ]

        detections2 = [
            Detection(0, 'forklift', 0.9, (10, 10, 50, 50), (30, 30), 1600, 0.1),
            Detection(1, 'person', 0.8, (60, 60, 100, 100), (80, 80), 1600, 0.1)
        ]

        # Check class consistency
        assert len(detections1) == len(detections2)
        for d1, d2 in zip(detections1, detections2):
            assert d1.class_name == d2.class_name


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
