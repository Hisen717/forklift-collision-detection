"""
Unit Tests for Collision Detection Algorithm
Tests collision detection logic, tracking, and risk assessment
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add vision module to path
vision_path = Path(__file__).parent.parent.parent / "vision"
sys.path.insert(0, str(vision_path))

from vision.models.detector import Detection
from vision.models.collision_detector import (
    CollisionDetector, TrackingObject, CollisionEvent
)


class TestCollisionDetection:
    """Test collision detection algorithm"""

    @pytest.fixture
    def detector(self):
        """Create collision detector instance"""
        return CollisionDetector(
            time_window=2.0,
            distance_threshold=50.0,  # pixels
            velocity_threshold=5.0,
            collision_confidence_threshold=0.7
        )

    def test_collision_detector_initialization(self, detector):
        """Test collision detector initializes correctly"""
        assert detector is not None
        assert detector.time_window == 2.0
        assert detector.distance_threshold == 50.0
        assert detector.velocity_threshold == 5.0
        assert len(detector.tracked_objects) == 0

    def test_distance_calculation(self, detector):
        """Test Euclidean distance calculation"""
        pos1 = (0.0, 0.0)
        pos2 = (3.0, 4.0)
        distance = detector._calculate_distance(pos1, pos2)
        assert abs(distance - 5.0) < 0.01

    def test_distance_calculation_same_point(self, detector):
        """Test distance calculation for same point"""
        pos1 = (10.0, 20.0)
        pos2 = (10.0, 20.0)
        distance = detector._calculate_distance(pos1, pos2)
        assert distance == 0.0

    def test_track_creation(self, detector):
        """Test new track creation from detection"""
        detections = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0)
        ]

        collisions = detector.update(detections, 0.0)

        assert len(detector.tracked_objects) == 1
        assert len(collisions) == 0

        track = list(detector.tracked_objects.values())[0]
        assert track.class_name == 'forklift'
        assert track.confidence == 0.9
        assert len(track.positions) == 1

    def test_track_update(self, detector):
        """Test track update with new detection"""
        # First frame
        detections1 = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0)
        ]
        detector.update(detections1, 0.0)

        # Second frame - object moved
        detections2 = [
            Detection(0, 'forklift', 0.9, (110, 110, 210, 210), (160, 160), 10000, 0.1)
        ]
        detector.update(detections2, 0.1)

        assert len(detector.tracked_objects) == 1
        track = list(detector.tracked_objects.values())[0]
        assert len(track.positions) == 2
        assert len(track.velocities) == 1

    def test_velocity_calculation(self, detector):
        """Test velocity calculation from position history"""
        # Create track with position history
        detections = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0),
        ]
        detector.update(detections, 0.0)

        # Move 10 pixels in 0.1 seconds
        detections = [
            Detection(0, 'forklift', 0.9, (110, 110, 210, 210), (160, 160), 10000, 0.1)
        ]
        detector.update(detections, 0.1)

        track = list(detector.tracked_objects.values())[0]
        assert len(track.velocities) == 1

        # Velocity should be ~100 pixels/second in both x and y
        vx, vy = track.velocities[0]
        assert abs(vx - 100.0) < 1.0
        assert abs(vy - 100.0) < 1.0

    def test_collision_detection_close_objects(self, detector):
        """Test collision detection for close objects"""
        # Frame 1: Two objects far apart
        detections1 = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0),
            Detection(1, 'person', 0.8, (300, 300, 350, 400), (325, 350), 5000, 0.0)
        ]
        collisions1 = detector.update(detections1, 0.0)
        assert len(collisions1) == 0

        # Frame 2: Objects moving closer
        detections2 = [
            Detection(0, 'forklift', 0.9, (120, 120, 220, 220), (170, 170), 10000, 0.1),
            Detection(1, 'person', 0.8, (280, 280, 330, 380), (305, 330), 5000, 0.1)
        ]
        collisions2 = detector.update(detections2, 0.1)
        assert len(collisions2) == 0  # Still not close enough

        # Frame 3: Objects very close (collision)
        detections3 = [
            Detection(0, 'forklift', 0.9, (150, 150, 250, 250), (200, 200), 10000, 0.2),
            Detection(1, 'person', 0.8, (180, 180, 230, 280), (205, 230), 5000, 0.2)
        ]
        collisions3 = detector.update(detections3, 0.2)

        # Should detect collision
        assert len(collisions3) > 0
        collision = collisions3[0]
        assert collision.object1_class in ['forklift', 'person']
        assert collision.object2_class in ['forklift', 'person']

    def test_collision_severity_person_involved(self, detector):
        """Test collision severity is high when person involved"""
        obj1 = TrackingObject(
            track_id="track_0",
            class_name="forklift",
            positions=[(100, 100)],
            velocities=[(50, 50)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.9
        )

        obj2 = TrackingObject(
            track_id="track_1",
            class_name="person",
            positions=[(110, 110)],
            velocities=[(-30, -30)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.8
        )

        severity = detector._determine_severity(obj1, obj2, 5.0)
        assert severity == 'high'

    def test_collision_severity_high_velocity(self, detector):
        """Test collision severity based on velocity"""
        obj1 = TrackingObject(
            track_id="track_0",
            class_name="forklift",
            positions=[(100, 100)],
            velocities=[(100, 100)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.9
        )

        obj2 = TrackingObject(
            track_id="track_1",
            class_name="vehicle",
            positions=[(110, 110)],
            velocities=[(-100, -100)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.8
        )

        # High relative velocity
        severity = detector._determine_severity(obj1, obj2, 10.0)
        assert severity == 'high'

        # Medium relative velocity
        severity = detector._determine_severity(obj1, obj2, 2.0)
        assert severity == 'medium'

        # Low relative velocity
        severity = detector._determine_severity(obj1, obj2, 1.0)
        assert severity == 'low'

    def test_collision_confidence_calculation(self, detector):
        """Test collision confidence score calculation"""
        obj1 = TrackingObject(
            track_id="track_0",
            class_name="forklift",
            positions=[(100, 100)],
            velocities=[(50, 50)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.9
        )

        obj2 = TrackingObject(
            track_id="track_1",
            class_name="person",
            positions=[(110, 110)],
            velocities=[(-30, -30)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.8
        )

        # Close distance, high velocity
        confidence = detector._calculate_collision_confidence(obj1, obj2, 5.0, 8.0)
        assert 0.0 <= confidence <= 1.0
        assert confidence > 0.7  # Should be high confidence

    def test_collision_point_calculation(self, detector):
        """Test collision point is midpoint between objects"""
        pos1 = (100.0, 100.0)
        pos2 = (200.0, 300.0)

        collision_point = detector._calculate_collision_point(pos1, pos2)

        assert collision_point == (150.0, 200.0)

    def test_track_cleanup(self, detector):
        """Test old tracks are removed"""
        # Create track at t=0
        detections = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0)
        ]
        detector.update(detections, 0.0)
        assert len(detector.tracked_objects) == 1

        # Update at t=10 (beyond max_age of 5 seconds)
        detector._clean_old_tracks(10.0)
        assert len(detector.tracked_objects) == 0

    def test_relative_velocity_calculation(self, detector):
        """Test relative velocity calculation"""
        obj1 = TrackingObject(
            track_id="track_0",
            class_name="forklift",
            positions=[(100, 100)],
            velocities=[(50, 0)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.9
        )

        obj2 = TrackingObject(
            track_id="track_1",
            class_name="person",
            positions=[(200, 100)],
            velocities=[(-30, 0)],
            timestamps=[0.0],
            last_seen=0.0,
            confidence=0.8
        )

        rel_velocity = detector._calculate_relative_velocity(obj1, obj2)
        # Relative velocity should be 50 - (-30) = 80
        assert abs(rel_velocity - 80.0) < 1.0

    def test_multiple_collisions(self, detector):
        """Test detection of multiple simultaneous collisions"""
        # Three objects: forklift, person1, person2
        detections = [
            Detection(0, 'forklift', 0.9, (100, 100, 200, 200), (150, 150), 10000, 0.0),
            Detection(1, 'person', 0.8, (140, 140, 180, 220), (160, 180), 1600, 0.0),
            Detection(1, 'person', 0.8, (180, 180, 220, 260), (200, 220), 1600, 0.0)
        ]
        detector.update(detections, 0.0)

        # Move objects closer
        detections = [
            Detection(0, 'forklift', 0.9, (110, 110, 210, 210), (160, 160), 10000, 0.1),
            Detection(1, 'person', 0.8, (145, 145, 185, 225), (165, 185), 1600, 0.1),
            Detection(1, 'person', 0.8, (185, 185, 225, 265), (205, 225), 1600, 0.1)
        ]
        collisions = detector.update(detections, 0.1)

        # Could detect multiple collisions
        assert len(detector.tracked_objects) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
