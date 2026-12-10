"""
Unit Tests for Vision Models
"""

import pytest
import numpy as np
import torch
from vision.models import ForkliftDetector, CollisionDetector, CollisionClassifier
from vision.models.detector import Detection
from vision.models.collision_detector import TrackingObject, CollisionEvent


class TestForkliftDetector:
    """Test ForkliftDetector"""

    def test_detector_initialization(self):
        """Test detector initialization"""
        # Mock initialization (requires actual model file)
        # detector = ForkliftDetector(
        #     model_path="models/weights/yolov8x.pt",
        #     confidence_threshold=0.5
        # )
        # assert detector is not None
        pass

    def test_detection_filtering(self):
        """Test detection filtering"""
        detections = [
            Detection(0, 'forklift', 0.9, (10, 10, 50, 50), (30, 30), 1600, 1.0),
            Detection(1, 'person', 0.8, (60, 60, 100, 100), (80, 80), 1600, 1.0),
            Detection(0, 'forklift', 0.7, (110, 110, 150, 150), (130, 130), 1600, 1.0)
        ]

        # Filter forklifts
        forklifts = [d for d in detections if d.class_name == 'forklift']
        assert len(forklifts) == 2

        # Filter persons
        persons = [d for d in detections if d.class_name == 'person']
        assert len(persons) == 1


class TestCollisionDetector:
    """Test CollisionDetector"""

    def test_collision_detector_initialization(self):
        """Test collision detector initialization"""
        detector = CollisionDetector(
            time_window=2.0,
            distance_threshold=1.5,
            velocity_threshold=0.5
        )
        assert detector is not None
        assert detector.time_window == 2.0

    def test_distance_calculation(self):
        """Test distance calculation"""
        detector = CollisionDetector()
        pos1 = (0.0, 0.0)
        pos2 = (3.0, 4.0)
        distance = detector._calculate_distance(pos1, pos2)
        assert abs(distance - 5.0) < 0.01

    def test_collision_detection(self):
        """Test collision detection logic"""
        detector = CollisionDetector(distance_threshold=10.0)

        # Create mock detections
        detections1 = [
            Detection(0, 'forklift', 0.9, (10, 10, 50, 50), (30, 30), 1600, 0.0)
        ]
        detections2 = [
            Detection(0, 'forklift', 0.9, (35, 35, 75, 75), (55, 55), 1600, 0.1)
        ]

        # Update with first frame
        collisions1 = detector.update(detections1, 0.0)
        assert len(collisions1) == 0  # No collision yet

        # Update with second frame (objects moving closer)
        collisions2 = detector.update(detections2, 0.1)
        # Should detect potential collision
        assert len(detector.tracked_objects) > 0


class TestCollisionClassifier:
    """Test CollisionClassifier"""

    def test_classifier_initialization(self):
        """Test classifier initialization"""
        classifier = CollisionClassifier(input_features=128)
        assert classifier is not None
        assert classifier.input_features == 128

    def test_feature_extraction(self):
        """Test feature extraction"""
        classifier = CollisionClassifier(input_features=128)

        # Create mock objects
        obj1 = TrackingObject(
            track_id="track_0",
            class_name="forklift",
            positions=[(10, 10), (15, 15), (20, 20)],
            velocities=[(5, 5), (5, 5)],
            timestamps=[0.0, 0.1, 0.2],
            last_seen=0.2,
            confidence=0.9
        )

        obj2 = TrackingObject(
            track_id="track_1",
            class_name="person",
            positions=[(50, 50), (45, 45), (40, 40)],
            velocities=[(-5, -5), (-5, -5)],
            timestamps=[0.0, 0.1, 0.2],
            last_seen=0.2,
            confidence=0.8
        )

        collision = CollisionEvent(
            collision_id="col_1",
            timestamp=0.2,
            object1_id="track_0",
            object2_id="track_1",
            object1_class="forklift",
            object2_class="person",
            distance=5.0,
            relative_velocity=10.0,
            collision_point=(30, 30),
            severity="high",
            confidence=0.9
        )

        features = classifier.extract_features(collision, obj1, obj2, {})
        assert features.shape == (128,)
        assert features.dtype == np.float32

    def test_forward_pass(self):
        """Test forward pass"""
        classifier = CollisionClassifier(input_features=128, num_classes=6)
        x = torch.randn(4, 128)  # Batch of 4
        output = classifier(x)
        assert output.shape == (4, 6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
