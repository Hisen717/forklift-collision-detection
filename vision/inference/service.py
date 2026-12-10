"""
Inference Service
Real-time video inference service for collision detection
"""

import asyncio
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass
import numpy as np
import cv2
from queue import Queue
import threading

from ..models import ForkliftDetector, CollisionDetector, CollisionClassifier
from ..preprocessing import VideoPreprocessor, DualCameraSync

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Inference result"""
    timestamp: float
    frame_id: str
    detections: List
    collisions: List
    classifications: List
    processing_time: float


class InferenceService:
    """
    Real-time inference service
    Processes video streams and detects collisions
    """

    def __init__(
        self,
        detector_config: Dict,
        collision_config: Dict,
        classifier_config: Dict,
        preprocessing_config: Dict
    ):
        """
        Initialize inference service

        Args:
            detector_config: Object detector configuration
            collision_config: Collision detector configuration
            classifier_config: Collision classifier configuration
            preprocessing_config: Preprocessing configuration
        """
        # Initialize components
        self.detector = ForkliftDetector(
            model_path=detector_config['weights_path'],
            confidence_threshold=detector_config['confidence_threshold'],
            iou_threshold=detector_config['iou_threshold'],
            device=detector_config['device']
        )

        self.collision_detector = CollisionDetector(
            time_window=collision_config['time_window'],
            distance_threshold=collision_config['distance_threshold'],
            velocity_threshold=collision_config['velocity_threshold'],
            collision_confidence_threshold=collision_config['collision_confidence_threshold']
        )

        self.classifier = CollisionClassifier(
            input_features=classifier_config['input_features']
        )
        # Load classifier weights if available
        # self.classifier.load_state_dict(torch.load(classifier_config['model_path']))

        self.preprocessor = VideoPreprocessor(
            target_size=tuple(preprocessing_config['input_size']),
            normalize=preprocessing_config['normalize'],
            mean=tuple(preprocessing_config['mean']),
            std=tuple(preprocessing_config['std'])
        )

        self.camera_sync = DualCameraSync(
            sync_method=preprocessing_config.get('sync_method', 'timestamp'),
            max_delay=preprocessing_config.get('max_delay', 0.1)
        )

        # Processing queues
        self.input_queue = Queue(maxsize=100)
        self.output_queue = Queue(maxsize=100)

        # State
        self.running = False
        self.processing_thread = None

        logger.info("Inference service initialized")

    def start(self):
        """Start inference service"""
        if self.running:
            logger.warning("Service already running")
            return

        self.running = True
        self.processing_thread = threading.Thread(target=self._processing_loop)
        self.processing_thread.start()
        logger.info("Inference service started")

    def stop(self):
        """Stop inference service"""
        self.running = False
        if self.processing_thread:
            self.processing_thread.join()
        logger.info("Inference service stopped")

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        camera_id: str = "helmet_cam",
        frame_id: Optional[str] = None
    ) -> Optional[InferenceResult]:
        """
        Process a single frame

        Args:
            frame: Input frame (BGR format)
            timestamp: Frame timestamp
            camera_id: Camera identifier
            frame_id: Frame identifier

        Returns:
            Inference result or None
        """
        import time
        start_time = time.time()

        try:
            # Preprocess frame
            processed_frame = self.preprocessor.preprocess(frame)

            # Run object detection
            detections = self.detector.detect(frame, timestamp)

            # Update collision detector
            collisions = self.collision_detector.update(detections, timestamp)

            # Classify collisions
            classifications = []
            if collisions:
                tracks = self.collision_detector.get_active_tracks()
                track_dict = {t.track_id: t for t in tracks}

                for collision in collisions:
                    obj1 = track_dict.get(collision.object1_id)
                    obj2 = track_dict.get(collision.object2_id)

                    if obj1 and obj2:
                        classification = self.classifier.classify(
                            collision, obj1, obj2
                        )
                        classifications.append(classification)

            processing_time = time.time() - start_time

            result = InferenceResult(
                timestamp=timestamp,
                frame_id=frame_id or f"frame_{timestamp}",
                detections=detections,
                collisions=collisions,
                classifications=classifications,
                processing_time=processing_time
            )

            return result

        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            return None

    def process_dual_camera_frame(
        self,
        helmet_frame: np.ndarray,
        vehicle_frame: np.ndarray,
        timestamp: float
    ) -> Optional[InferenceResult]:
        """
        Process synchronized dual camera frames

        Args:
            helmet_frame: Helmet camera frame
            vehicle_frame: Vehicle camera frame
            timestamp: Timestamp

        Returns:
            Combined inference result
        """
        # Add frames to sync buffer
        self.camera_sync.add_frame('helmet_cam', helmet_frame, timestamp)
        self.camera_sync.add_frame('vehicle_cam', vehicle_frame, timestamp)

        # Get synchronized frames
        synced = self.camera_sync.get_synchronized_frames()
        if not synced:
            return None

        # Process helmet camera (primary)
        result = self.process_frame(
            synced['helmet']['frame'],
            synced['helmet']['timestamp'],
            camera_id='helmet_cam'
        )

        # TODO: Merge vehicle camera detections
        # For now, just use helmet camera

        return result

    def _processing_loop(self):
        """Background processing loop"""
        while self.running:
            try:
                if not self.input_queue.empty():
                    task = self.input_queue.get(timeout=0.1)

                    # Process frame
                    result = self.process_frame(
                        task['frame'],
                        task['timestamp'],
                        task.get('camera_id', 'helmet_cam'),
                        task.get('frame_id')
                    )

                    if result:
                        self.output_queue.put(result)

            except Exception as e:
                logger.error(f"Processing loop error: {e}")

    def submit_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        camera_id: str = "helmet_cam",
        frame_id: Optional[str] = None
    ):
        """Submit frame for async processing"""
        task = {
            'frame': frame,
            'timestamp': timestamp,
            'camera_id': camera_id,
            'frame_id': frame_id
        }
        self.input_queue.put(task)

    def get_result(self, timeout: float = 1.0) -> Optional[InferenceResult]:
        """Get processing result"""
        try:
            return self.output_queue.get(timeout=timeout)
        except:
            return None

    def get_stats(self) -> Dict:
        """Get service statistics"""
        return {
            'running': self.running,
            'input_queue_size': self.input_queue.qsize(),
            'output_queue_size': self.output_queue.qsize(),
            'active_tracks': len(self.collision_detector.tracked_objects),
            'total_collisions': len(self.collision_detector.collision_history)
        }
