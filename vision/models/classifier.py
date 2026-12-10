"""
Collision Cause Classification Model
Classifies collision causes: blind spot, speeding, pedestrian, cargo drop, etc.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
import logging

from .collision_detector import CollisionEvent, TrackingObject

logger = logging.getLogger(__name__)


@dataclass
class CollisionClassification:
    """Collision classification result"""
    collision_id: str
    primary_cause: str
    confidence: float
    all_causes: Dict[str, float]  # All cause probabilities
    contributing_factors: List[str]


class CollisionClassifier(nn.Module):
    """
    Neural network for collision cause classification
    Analyzes collision context and classifies the root cause
    """

    CAUSES = [
        'blind_spot',
        'speeding',
        'pedestrian',
        'cargo_drop',
        'improper_operation',
        'equipment_failure'
    ]

    def __init__(
        self,
        input_features: int = 128,
        hidden_dim: int = 256,
        num_classes: int = 6
    ):
        """
        Initialize classifier

        Args:
            input_features: Number of input features
            hidden_dim: Hidden layer dimension
            num_classes: Number of collision cause classes
        """
        super().__init__()

        self.input_features = input_features
        self.num_classes = num_classes

        # Feature extraction network
        self.feature_net = nn.Sequential(
            nn.Linear(input_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # Classification head
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input features [batch_size, input_features]

        Returns:
            Class logits [batch_size, num_classes]
        """
        features = self.feature_net(x)
        logits = self.classifier(features)
        return logits

    def extract_features(
        self,
        collision: CollisionEvent,
        obj1: TrackingObject,
        obj2: TrackingObject,
        frame_context: Dict
    ) -> np.ndarray:
        """
        Extract features from collision event for classification

        Args:
            collision: Collision event
            obj1: First object involved
            obj2: Second object involved
            frame_context: Additional frame context

        Returns:
            Feature vector
        """
        features = []

        # Object type features (one-hot encoding)
        obj_types = ['forklift', 'person', 'vehicle', 'cargo', 'obstacle']
        obj1_onehot = [1 if obj1.class_name == t else 0 for t in obj_types]
        obj2_onehot = [1 if obj2.class_name == t else 0 for t in obj_types]
        features.extend(obj1_onehot)
        features.extend(obj2_onehot)

        # Distance and velocity features
        features.append(collision.distance / 100.0)  # Normalized
        features.append(collision.relative_velocity / 10.0)  # Normalized

        # Object motion features
        if obj1.velocities:
            vel1 = obj1.velocities[-1]
            speed1 = np.sqrt(vel1[0]**2 + vel1[1]**2)
            features.append(speed1 / 10.0)
        else:
            features.append(0.0)

        if obj2.velocities:
            vel2 = obj2.velocities[-1]
            speed2 = np.sqrt(vel2[0]**2 + vel2[1]**2)
            features.append(speed2 / 10.0)
        else:
            features.append(0.0)

        # Trajectory features
        if len(obj1.positions) >= 5:
            # Calculate trajectory curvature
            positions = np.array(obj1.positions[-5:])
            curvature = self._calculate_curvature(positions)
            features.append(curvature)
        else:
            features.append(0.0)

        if len(obj2.positions) >= 5:
            positions = np.array(obj2.positions[-5:])
            curvature = self._calculate_curvature(positions)
            features.append(curvature)
        else:
            features.append(0.0)

        # Collision angle
        if obj1.velocities and obj2.velocities:
            angle = self._calculate_collision_angle(
                obj1.velocities[-1], obj2.velocities[-1]
            )
            features.append(angle / 180.0)  # Normalized to [0, 1]
        else:
            features.append(0.0)

        # Severity encoding
        severity_map = {'low': 0.33, 'medium': 0.66, 'high': 1.0}
        features.append(severity_map.get(collision.severity, 0.5))

        # Frame context features
        features.append(frame_context.get('visibility', 1.0))
        features.append(frame_context.get('congestion', 0.0))
        features.append(frame_context.get('forklift_speed', 0.0) / 10.0)

        # Pad to input_features size
        while len(features) < self.input_features:
            features.append(0.0)

        return np.array(features[:self.input_features], dtype=np.float32)

    def classify(
        self,
        collision: CollisionEvent,
        obj1: TrackingObject,
        obj2: TrackingObject,
        frame_context: Dict = None
    ) -> CollisionClassification:
        """
        Classify collision cause

        Args:
            collision: Collision event
            obj1: First object
            obj2: Second object
            frame_context: Additional context

        Returns:
            Classification result
        """
        if frame_context is None:
            frame_context = {}

        # Extract features
        features = self.extract_features(collision, obj1, obj2, frame_context)
        features_tensor = torch.from_numpy(features).unsqueeze(0)

        # Run inference
        self.eval()
        with torch.no_grad():
            logits = self.forward(features_tensor)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()

        # Get primary cause
        primary_idx = np.argmax(probs)
        primary_cause = self.CAUSES[primary_idx]
        confidence = float(probs[primary_idx])

        # Get all causes
        all_causes = {
            cause: float(prob)
            for cause, prob in zip(self.CAUSES, probs)
        }

        # Get contributing factors (causes with prob > 0.2)
        contributing = [
            cause for cause, prob in all_causes.items()
            if prob > 0.2 and cause != primary_cause
        ]

        return CollisionClassification(
            collision_id=collision.collision_id,
            primary_cause=primary_cause,
            confidence=confidence,
            all_causes=all_causes,
            contributing_factors=contributing
        )

    def _calculate_curvature(self, positions: np.ndarray) -> float:
        """Calculate trajectory curvature"""
        if len(positions) < 3:
            return 0.0

        # Simple curvature estimation using angle changes
        vectors = np.diff(positions, axis=0)
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
        angle_changes = np.diff(angles)
        curvature = np.mean(np.abs(angle_changes))

        return float(curvature)

    def _calculate_collision_angle(
        self,
        vel1: Tuple[float, float],
        vel2: Tuple[float, float]
    ) -> float:
        """Calculate angle between velocity vectors"""
        v1 = np.array(vel1)
        v2 = np.array(vel2)

        # Normalize
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        v1_norm = v1 / norm1
        v2_norm = v2 / norm2

        # Calculate angle
        cos_angle = np.dot(v1_norm, v2_norm)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))

        return float(np.degrees(angle))
