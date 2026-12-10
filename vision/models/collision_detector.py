"""
Collision Detection Algorithm
Analyzes object trajectories and detects potential/actual collisions
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import logging
import uuid

from .detector import Detection

logger = logging.getLogger(__name__)


@dataclass
class TrackingObject:
    """Tracked object with motion history"""
    track_id: str
    class_name: str
    positions: List[Tuple[float, float]] = field(default_factory=list)
    velocities: List[Tuple[float, float]] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    last_seen: float = 0.0
    confidence: float = 0.0


@dataclass
class CollisionEvent:
    """Collision event information"""
    collision_id: str
    timestamp: float
    object1_id: str
    object2_id: str
    object1_class: str
    object2_class: str
    distance: float
    relative_velocity: float
    collision_point: Tuple[float, float]
    severity: str  # low, medium, high
    confidence: float


class CollisionDetector:
    """
    Collision detection using object tracking and motion analysis
    Detects both actual collisions and near-miss events
    """

    def __init__(
        self,
        time_window: float = 2.0,
        distance_threshold: float = 1.5,
        velocity_threshold: float = 0.5,
        collision_confidence_threshold: float = 0.8
    ):
        """
        Initialize collision detector

        Args:
            time_window: Time window for trajectory analysis (seconds)
            distance_threshold: Distance threshold for collision (meters)
            velocity_threshold: Minimum velocity for collision (m/s)
            collision_confidence_threshold: Minimum confidence for collision
        """
        self.time_window = time_window
        self.distance_threshold = distance_threshold
        self.velocity_threshold = velocity_threshold
        self.collision_confidence_threshold = collision_confidence_threshold

        # Tracking state
        self.tracked_objects: Dict[str, TrackingObject] = {}
        self.collision_history: List[CollisionEvent] = []
        self.next_track_id = 0

    def update(
        self,
        detections: List[Detection],
        timestamp: float
    ) -> List[CollisionEvent]:
        """
        Update tracker with new detections and detect collisions

        Args:
            detections: List of detections from current frame
            timestamp: Current timestamp

        Returns:
            List of detected collision events
        """
        # Update tracks
        self._update_tracks(detections, timestamp)

        # Detect collisions
        collisions = self._detect_collisions(timestamp)

        # Clean old tracks
        self._clean_old_tracks(timestamp)

        return collisions

    def _update_tracks(
        self,
        detections: List[Detection],
        timestamp: float
    ):
        """Update object tracks with new detections"""
        # Simple nearest-neighbor tracking
        unmatched_detections = list(detections)
        matched_tracks = set()
        max_match_distance = max(100.0, self.distance_threshold * 5.0)

        # Match detections to existing tracks
        for track_id, track in self.tracked_objects.items():
            if not unmatched_detections:
                break

            # Find closest detection
            min_dist = float('inf')
            best_match = None

            for det in unmatched_detections:
                if det.class_name != track.class_name:
                    continue

                dist = np.sqrt(
                    (det.center[0] - track.positions[-1][0])**2 +
                    (det.center[1] - track.positions[-1][1])**2
                )

                if dist < min_dist and dist < max_match_distance:
                    min_dist = dist
                    best_match = det

            if best_match:
                # Update track
                track.positions.append(best_match.center)
                track.timestamps.append(timestamp)
                track.last_seen = timestamp
                track.confidence = best_match.confidence

                # Calculate velocity
                if len(track.positions) >= 2:
                    dt = track.timestamps[-1] - track.timestamps[-2]
                    if dt > 0:
                        dx = track.positions[-1][0] - track.positions[-2][0]
                        dy = track.positions[-1][1] - track.positions[-2][1]
                        vx = dx / dt
                        vy = dy / dt
                        track.velocities.append((vx, vy))

                unmatched_detections.remove(best_match)
                matched_tracks.add(track_id)

        # Create new tracks for unmatched detections
        for det in unmatched_detections:
            track_id = f"track_{self.next_track_id}"
            self.next_track_id += 1

            track = TrackingObject(
                track_id=track_id,
                class_name=det.class_name,
                positions=[det.center],
                timestamps=[timestamp],
                last_seen=timestamp,
                confidence=det.confidence
            )
            self.tracked_objects[track_id] = track

    def _detect_collisions(
        self,
        timestamp: float
    ) -> List[CollisionEvent]:
        """Detect collisions between tracked objects"""
        collisions = []

        # Check all pairs of objects
        track_list = list(self.tracked_objects.values())
        for i in range(len(track_list)):
            for j in range(i + 1, len(track_list)):
                obj1 = track_list[i]
                obj2 = track_list[j]

                # Check if objects have enough history
                if len(obj1.positions) < 2 or len(obj2.positions) < 2:
                    continue

                # Calculate current distance
                distance = self._calculate_distance(
                    obj1.positions[-1],
                    obj2.positions[-1]
                )

                # Check if collision occurred
                if distance < self.distance_threshold:
                    # Calculate relative velocity
                    rel_velocity = self._calculate_relative_velocity(obj1, obj2)

                    # Check if objects are moving
                    if rel_velocity > self.velocity_threshold:
                        # Calculate collision confidence
                        confidence = self._calculate_collision_confidence(
                            obj1, obj2, distance, rel_velocity
                        )

                        if confidence >= self.collision_confidence_threshold:
                            # Determine severity
                            severity = self._determine_severity(
                                obj1, obj2, rel_velocity
                            )

                            # Create collision event
                            collision = CollisionEvent(
                                collision_id=str(uuid.uuid4()),
                                timestamp=timestamp,
                                object1_id=obj1.track_id,
                                object2_id=obj2.track_id,
                                object1_class=obj1.class_name,
                                object2_class=obj2.class_name,
                                distance=distance,
                                relative_velocity=rel_velocity,
                                collision_point=self._calculate_collision_point(
                                    obj1.positions[-1],
                                    obj2.positions[-1]
                                ),
                                severity=severity,
                                confidence=confidence
                            )

                            collisions.append(collision)
                            self.collision_history.append(collision)

                            logger.warning(
                                f"Collision detected: {obj1.class_name} vs {obj2.class_name}, "
                                f"severity={severity}, confidence={confidence:.2f}"
                            )

        return collisions

    def _calculate_distance(
        self,
        pos1: Tuple[float, float],
        pos2: Tuple[float, float]
    ) -> float:
        """Calculate Euclidean distance between two positions"""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def _calculate_relative_velocity(
        self,
        obj1: TrackingObject,
        obj2: TrackingObject
    ) -> float:
        """Calculate relative velocity magnitude"""
        if not obj1.velocities or not obj2.velocities:
            return 0.0

        v1 = np.array(obj1.velocities[-1])
        v2 = np.array(obj2.velocities[-1])
        rel_vel = v1 - v2

        return float(np.linalg.norm(rel_vel))

    def _calculate_collision_confidence(
        self,
        obj1: TrackingObject,
        obj2: TrackingObject,
        distance: float,
        rel_velocity: float
    ) -> float:
        """Calculate collision confidence score"""
        # Distance factor (closer = higher confidence)
        dist_factor = 1.0 - (distance / self.distance_threshold)

        # Velocity factor (faster = higher confidence)
        vel_factor = min(rel_velocity / 5.0, 1.0)

        # Detection confidence factor
        conf_factor = (obj1.confidence + obj2.confidence) / 2.0

        # Combined confidence
        confidence = (dist_factor * 0.4 + vel_factor * 0.3 + conf_factor * 0.3)

        return float(np.clip(confidence, 0.0, 1.0))

    def _determine_severity(
        self,
        obj1: TrackingObject,
        obj2: TrackingObject,
        rel_velocity: float
    ) -> str:
        """Determine collision severity"""
        # High severity: person involved or high velocity
        if 'person' in [obj1.class_name, obj2.class_name]:
            return 'high'

        if rel_velocity > 3.0:
            return 'high'
        elif rel_velocity > 1.5:
            return 'medium'
        else:
            return 'low'

    def _calculate_collision_point(
        self,
        pos1: Tuple[float, float],
        pos2: Tuple[float, float]
    ) -> Tuple[float, float]:
        """Calculate collision point (midpoint)"""
        return (
            (pos1[0] + pos2[0]) / 2.0,
            (pos1[1] + pos2[1]) / 2.0
        )

    def _clean_old_tracks(self, timestamp: float):
        """Remove tracks that haven't been seen recently"""
        max_age = 5.0  # seconds
        to_remove = [
            track_id for track_id, track in self.tracked_objects.items()
            if timestamp - track.last_seen > max_age
        ]

        for track_id in to_remove:
            del self.tracked_objects[track_id]

    def get_active_tracks(self) -> List[TrackingObject]:
        """Get all active tracks"""
        return list(self.tracked_objects.values())
