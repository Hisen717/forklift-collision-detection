"""
Object Detection Model using YOLO v8/v9
Detects forklifts, people, vehicles, cargo, and obstacles
"""

import torch
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Detection result"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]
    area: float
    timestamp: float


class ForkliftDetector:
    """
    YOLO-based object detector for forklift collision detection system
    Supports YOLOv8 and YOLOv9 models
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        classes: Optional[List[str]] = None
    ):
        """
        Initialize detector

        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on
            classes: List of class names to detect
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.classes = classes or [
            'forklift', 'person', 'vehicle', 'cargo', 'obstacle'
        ]

        # Load model
        self.model = self._load_model()
        logger.info(f"Loaded detector model from {model_path}")

    def _load_model(self) -> YOLO:
        """Load YOLO model"""
        try:
            model = YOLO(self.model_path)
            model.to(self.device)
            return model
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def detect(
        self,
        frame: np.ndarray,
        timestamp: float
    ) -> List[Detection]:
        """
        Detect objects in a frame

        Args:
            frame: Input frame (BGR format)
            timestamp: Frame timestamp

        Returns:
            List of detections
        """
        try:
            # Run inference
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False
            )[0]

            # Parse results
            detections = []
            if results.boxes is not None:
                boxes = results.boxes.cpu().numpy()

                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])

                    # Calculate center and area
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    area = (x2 - x1) * (y2 - y1)

                    detection = Detection(
                        class_id=cls_id,
                        class_name=self.classes[cls_id] if cls_id < len(self.classes) else f"class_{cls_id}",
                        confidence=conf,
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        center=(float(center_x), float(center_y)),
                        area=float(area),
                        timestamp=timestamp
                    )
                    detections.append(detection)

            return detections

        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []

    def detect_batch(
        self,
        frames: List[np.ndarray],
        timestamps: List[float]
    ) -> List[List[Detection]]:
        """
        Detect objects in multiple frames

        Args:
            frames: List of input frames
            timestamps: List of frame timestamps

        Returns:
            List of detection lists
        """
        results = []
        for frame, timestamp in zip(frames, timestamps):
            detections = self.detect(frame, timestamp)
            results.append(detections)
        return results

    def get_forklift_detections(
        self,
        detections: List[Detection]
    ) -> List[Detection]:
        """Filter forklift detections"""
        return [d for d in detections if d.class_name == 'forklift']

    def get_person_detections(
        self,
        detections: List[Detection]
    ) -> List[Detection]:
        """Filter person detections"""
        return [d for d in detections if d.class_name == 'person']
