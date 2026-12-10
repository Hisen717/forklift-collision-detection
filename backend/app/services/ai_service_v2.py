"""
AI Service Interface for Backend Integration (Enhanced Version)
Provides video analysis and real-time frame analysis with metrics and fallback
"""

import time
import uuid
from typing import Union, Optional, Dict, List
import numpy as np
import base64
import cv2
import logging

try:
    from app.core.config import settings
    from app.services.ai_metrics import (
        track_inference_time,
        record_collision,
        record_video_processed,
        record_frame_processed,
        update_active_tracks,
        set_model_loaded,
        set_service_info,
        metrics_collector,
        ai_error_total
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Metrics not available, running without monitoring")

logger = logging.getLogger(__name__)


class AIServiceEnhanced:
    """
    Enhanced AI Service with metrics, fallback, and configuration
    """

    def __init__(self, mode: Optional[str] = None):
        """
        Initialize AI service

        Args:
            mode: "mock" for testing, "real" for production (defaults to settings.AI_MODE)
        """
        if METRICS_AVAILABLE:
            self.mode = mode or settings.AI_MODE
            self.settings = settings
        else:
            self.mode = mode or "mock"
            self.settings = None

        self.vision_service = None
        self.retry_count = 0

        # Set service info
        if METRICS_AVAILABLE:
            set_service_info(
                mode=self.mode,
                model_path=settings.YOLO_MODEL_PATH if hasattr(settings, 'YOLO_MODEL_PATH') else "unknown",
                device="cuda" if getattr(settings, 'AI_USE_GPU', False) else "cpu"
            )

        if self.mode == "real":
            self._initialize_vision_service()

    def _initialize_vision_service(self):
        """Initialize real vision service with fallback"""
        try:
            from vision.inference import InferenceService
            import yaml

            # Load config
            with open('vision/configs/model_config.yaml', 'r') as f:
                config = yaml.safe_load(f)

            # Override with settings if available
            if self.settings:
                config['detection']['weights_path'] = self.settings.YOLO_MODEL_PATH
                config['detection']['confidence_threshold'] = self.settings.DETECTION_CONFIDENCE_THRESHOLD
                config['detection']['iou_threshold'] = self.settings.IOU_THRESHOLD
                config['detection']['device'] = "cuda" if self.settings.AI_USE_GPU else "cpu"
                config['collision']['distance_threshold'] = self.settings.COLLISION_DISTANCE_THRESHOLD
                config['collision']['velocity_threshold'] = self.settings.COLLISION_VELOCITY_THRESHOLD

            # Initialize service
            self.vision_service = InferenceService(
                detector_config=config['detection'],
                collision_config=config['collision'],
                classifier_config=config['classification'],
                preprocessing_config=config['preprocessing']
            )
            self.vision_service.start()

            # Mark model as loaded
            if METRICS_AVAILABLE:
                set_model_loaded("yolov8", True)

            logger.info("Vision service initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize vision service: {e}")

            if METRICS_AVAILABLE:
                ai_error_total.labels(error_type="model_load_failed").inc()

            # Fallback strategy
            fallback_enabled = getattr(self.settings, 'AI_FALLBACK_TO_MOCK', True) if self.settings else True
            if fallback_enabled:
                logger.warning("Falling back to mock mode")
                self.mode = "mock"
                if METRICS_AVAILABLE:
                    set_model_loaded("yolov8", False)
            else:
                raise

    def analyze_video(
        self,
        video_path: str,
        camera_id: Optional[int] = None,
        options: dict = None
    ) -> dict:
        """
        Analyze video file for collision detection

        Args:
            video_path: Path to video file
            camera_id: Camera ID
            options: Analysis options

        Returns:
            Analysis result dictionary
        """
        start_time = time.time()

        try:
            if self.mode == "mock":
                result = self._analyze_video_mock(video_path, camera_id, options)
            else:
                result = self._analyze_video_real(video_path, camera_id, options)

            # Record metrics
            if METRICS_AVAILABLE:
                record_video_processed(result['status'])

                for collision in result.get('collisions', []):
                    record_collision(
                        severity=collision['severity'],
                        primary_cause=collision['primary_cause']
                    )

            return result

        except Exception as e:
            logger.error(f"Video analysis failed: {e}")
            if METRICS_AVAILABLE:
                ai_error_total.labels(error_type="video_analysis_failed").inc()
                record_video_processed("failed")
            raise

    def _analyze_video_mock(
        self,
        video_path: str,
        camera_id: Optional[int],
        options: dict
    ) -> dict:
        """Mock implementation for testing"""
        time.sleep(2)  # Simulate processing time

        # Generate mock collisions
        collisions = []
        num_collisions = np.random.randint(0, 3)

        for i in range(num_collisions):
            collision_id = str(uuid.uuid4())
            timestamp = np.random.uniform(5.0, 60.0)

            collision = {
                'collision_id': collision_id,
                'timestamp': round(timestamp, 2),
                'frame_number': int(timestamp * 30),
                'severity': np.random.choice(['low', 'medium', 'high']),
                'confidence': round(np.random.uniform(0.7, 0.95), 2),

                'object1': {
                    'class': 'forklift',
                    'track_id': f'track_{i*2}',
                    'bbox': [100, 200, 250, 400]
                },
                'object2': {
                    'class': np.random.choice(['person', 'vehicle', 'obstacle']),
                    'track_id': f'track_{i*2+1}',
                    'bbox': [300, 250, 380, 430]
                },

                'distance': round(np.random.uniform(0.5, 2.0), 2),
                'relative_velocity': round(np.random.uniform(1.0, 5.0), 2),
                'collision_point': [200, 300],

                'primary_cause': np.random.choice([
                    'blind_spot', 'speeding', 'pedestrian',
                    'cargo_drop', 'improper_operation', 'equipment_failure'
                ]),
                'cause_confidence': round(np.random.uniform(0.7, 0.9), 2),
                'all_causes': {
                    'blind_spot': 0.45,
                    'speeding': 0.25,
                    'pedestrian': 0.15,
                    'cargo_drop': 0.05,
                    'improper_operation': 0.05,
                    'equipment_failure': 0.05
                },
                'contributing_factors': [],

                'frame_path': f's3://bucket/frames/{collision_id}.jpg',
                'frame_before': f's3://bucket/frames/{collision_id}_before.jpg',
                'frame_after': f's3://bucket/frames/{collision_id}_after.jpg'
            }
            collisions.append(collision)

        return {
            'video_id': camera_id or 0,
            'status': 'completed',
            'has_collision': len(collisions) > 0,
            'collision_count': len(collisions),
            'collisions': collisions,
            'detections_summary': {
                'total_frames': 900,
                'analyzed_frames': 900,
                'forklift_count': 2,
                'person_count': 5,
                'vehicle_count': 1
            },
            'processing_time': 2.5,
            'error': None
        }

    def _analyze_video_real(
        self,
        video_path: str,
        camera_id: Optional[int],
        options: dict
    ) -> dict:
        """Real implementation using vision service"""
        if not self.vision_service:
            raise RuntimeError("Vision service not initialized")

        start_time = time.time()
        options = options or {}

        try:
            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_interval = options.get('frame_interval', getattr(self.settings, 'AI_FRAME_SKIP', 1) if self.settings else 1)

            collisions = []
            frame_number = 0
            analyzed_frames = 0

            # Process video
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Skip frames based on interval
                if frame_number % frame_interval != 0:
                    frame_number += 1
                    continue

                timestamp = frame_number / fps

                # Analyze frame
                result = self.vision_service.process_frame(
                    frame=frame,
                    timestamp=timestamp,
                    camera_id=f"camera_{camera_id}" if camera_id else "helmet_cam"
                )

                # Update active tracks
                if result and METRICS_AVAILABLE:
                    tracks = self.vision_service.collision_detector.get_active_tracks()
                    update_active_tracks(len(tracks))

                # Collect collisions
                if result and result.collisions:
                    for collision in result.collisions:
                        # Get classification if enabled
                        classification = None
                        if options.get('detect_reasons', True) and result.classifications:
                            classification = next(
                                (c for c in result.classifications if c.collision_id == collision.collision_id),
                                None
                            )

                        collision_data = {
                            'collision_id': collision.collision_id,
                            'timestamp': round(collision.timestamp, 2),
                            'frame_number': frame_number,
                            'severity': collision.severity,
                            'confidence': round(collision.confidence, 2),

                            'object1': {
                                'class': collision.object1_class,
                                'track_id': collision.object1_id,
                                'bbox': []
                            },
                            'object2': {
                                'class': collision.object2_class,
                                'track_id': collision.object2_id,
                                'bbox': []
                            },

                            'distance': round(collision.distance, 2),
                            'relative_velocity': round(collision.relative_velocity, 2),
                            'collision_point': list(collision.collision_point),

                            'primary_cause': classification.primary_cause if classification else 'unknown',
                            'cause_confidence': round(classification.confidence, 2) if classification else 0.0,
                            'all_causes': classification.all_causes if classification else {},
                            'contributing_factors': classification.contributing_factors if classification else [],

                            'frame_path': None,
                            'frame_before': None,
                            'frame_after': None
                        }
                        collisions.append(collision_data)

                analyzed_frames += 1
                frame_number += 1

            cap.release()

            processing_time = time.time() - start_time

            return {
                'video_id': camera_id or 0,
                'status': 'completed',
                'has_collision': len(collisions) > 0,
                'collision_count': len(collisions),
                'collisions': collisions,
                'detections_summary': {
                    'total_frames': total_frames,
                    'analyzed_frames': analyzed_frames,
                    'forklift_count': 0,
                    'person_count': 0,
                    'vehicle_count': 0
                },
                'processing_time': round(processing_time, 2),
                'error': None
            }

        except Exception as e:
            logger.error(f"Video analysis failed: {e}")
            return {
                'video_id': camera_id or 0,
                'status': 'failed',
                'has_collision': False,
                'collision_count': 0,
                'collisions': [],
                'detections_summary': {},
                'processing_time': time.time() - start_time,
                'error': str(e)
            }

    def analyze_frame(
        self,
        frame_data: Union[bytes, np.ndarray],
        camera_id: int,
        timestamp: float,
        frame_id: Optional[str] = None
    ) -> dict:
        """Analyze single frame"""
        start_time = time.time()

        try:
            if self.mode == "mock":
                result = self._analyze_frame_mock(frame_data, camera_id, timestamp, frame_id)
            else:
                result = self._analyze_frame_real(frame_data, camera_id, timestamp, frame_id)

            # Record metrics
            if METRICS_AVAILABLE:
                record_frame_processed(camera_id)
                metrics_collector.add_frame_time(camera_id, result['processing_time'])

                for collision in result.get('collisions', []):
                    record_collision(
                        severity=collision['severity'],
                        primary_cause='unknown'
                    )

            return result

        except Exception as e:
            logger.error(f"Frame analysis failed: {e}")
            if METRICS_AVAILABLE:
                ai_error_total.labels(error_type="frame_analysis_failed").inc()
            raise

    def _analyze_frame_mock(self, frame_data, camera_id, timestamp, frame_id):
        """Mock frame analysis"""
        time.sleep(0.05)
        frame_id = frame_id or str(uuid.uuid4())

        num_detections = np.random.randint(1, 5)
        detections = []

        for i in range(num_detections):
            detection = {
                'class_id': np.random.randint(0, 5),
                'class_name': np.random.choice(['forklift', 'person', 'vehicle', 'cargo', 'obstacle']),
                'confidence': round(np.random.uniform(0.6, 0.95), 2),
                'bbox': [
                    np.random.randint(0, 500),
                    np.random.randint(0, 500),
                    np.random.randint(500, 1000),
                    np.random.randint(500, 1000)
                ],
                'center': [np.random.randint(250, 750), np.random.randint(250, 750)],
                'area': np.random.randint(10000, 50000)
            }
            detections.append(detection)

        collision_risk = np.random.uniform(0.0, 1.0)
        risk_level = 'low' if collision_risk < 0.3 else 'medium' if collision_risk < 0.7 else 'high'

        return {
            'frame_id': frame_id,
            'timestamp': timestamp,
            'camera_id': camera_id,
            'detections': detections,
            'collisions': [],
            'collision_risk': round(collision_risk, 2),
            'risk_level': risk_level,
            'warning_message': '检测到潜在碰撞风险' if collision_risk > 0.7 else None,
            'processing_time': 0.05
        }

    def _analyze_frame_real(self, frame_data, camera_id, timestamp, frame_id):
        """Real frame analysis"""
        if not self.vision_service:
            raise RuntimeError("Vision service not initialized")

        start_time = time.time()
        frame_id = frame_id or str(uuid.uuid4())

        try:
            # Convert frame data
            if isinstance(frame_data, bytes):
                try:
                    frame_data = base64.b64decode(frame_data)
                except:
                    pass
                nparr = np.frombuffer(frame_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                frame = frame_data

            # Process frame
            result = self.vision_service.process_frame(
                frame=frame,
                timestamp=timestamp,
                camera_id=f"camera_{camera_id}",
                frame_id=frame_id
            )

            # Convert results
            detections = [
                {
                    'class_id': d.class_id,
                    'class_name': d.class_name,
                    'confidence': round(d.confidence, 2),
                    'bbox': list(d.bbox),
                    'center': list(d.center),
                    'area': round(d.area, 2)
                }
                for d in result.detections
            ]

            collisions = [
                {
                    'collision_id': c.collision_id,
                    'object1_id': c.object1_id,
                    'object2_id': c.object2_id,
                    'distance': round(c.distance, 2),
                    'severity': c.severity,
                    'confidence': round(c.confidence, 2)
                }
                for c in result.collisions
            ]

            collision_risk = max([c.confidence for c in result.collisions], default=0.0)
            risk_level = 'low' if collision_risk < 0.3 else 'medium' if collision_risk < 0.7 else 'high'

            processing_time = time.time() - start_time

            return {
                'frame_id': frame_id,
                'timestamp': timestamp,
                'camera_id': camera_id,
                'detections': detections,
                'collisions': collisions,
                'collision_risk': round(collision_risk, 2),
                'risk_level': risk_level,
                'warning_message': '检测到潜在碰撞风险' if collision_risk > 0.7 else None,
                'processing_time': round(processing_time, 3)
            }

        except Exception as e:
            logger.error(f"Frame analysis failed: {e}")
            return {
                'frame_id': frame_id,
                'timestamp': timestamp,
                'camera_id': camera_id,
                'detections': [],
                'collisions': [],
                'collision_risk': 0.0,
                'risk_level': 'low',
                'warning_message': None,
                'processing_time': time.time() - start_time
            }

    def shutdown(self):
        """Shutdown service"""
        if self.vision_service:
            self.vision_service.stop()
            if METRICS_AVAILABLE:
                set_model_loaded("yolov8", False)

    def get_metrics(self) -> dict:
        """Get service metrics"""
        if METRICS_AVAILABLE:
            return {
                'mode': self.mode,
                'model_loaded': self.vision_service is not None,
                'stats': metrics_collector.get_stats()
            }
        return {'mode': self.mode, 'model_loaded': self.vision_service is not None}


# Keep backward compatibility with original AIService
AIService = AIServiceEnhanced

# Global service instance
_ai_service = None


def get_ai_service(mode: Optional[str] = None) -> AIService:
    """Get or create AI service instance"""
    global _ai_service
    if _ai_service is None:
        _ai_service = AIService(mode=mode)
    return _ai_service


# Convenience functions
def analyze_video(video_path: str, camera_id: Optional[int] = None, options: dict = None) -> dict:
    """Analyze video file"""
    service = get_ai_service()
    return service.analyze_video(video_path, camera_id, options)


def analyze_frame(frame_data: Union[bytes, np.ndarray], camera_id: int, timestamp: float, frame_id: Optional[str] = None) -> dict:
    """Analyze single frame"""
    service = get_ai_service()
    return service.analyze_frame(frame_data, camera_id, timestamp, frame_id)
