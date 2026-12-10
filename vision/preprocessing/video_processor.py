"""
Video Preprocessing Pipeline
Handles video stream preprocessing, normalization, and augmentation
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class VideoPreprocessor:
    """
    Video preprocessing pipeline for collision detection
    Handles resizing, normalization, and quality enhancement
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        normalize: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        enhance_quality: bool = True
    ):
        """
        Initialize preprocessor

        Args:
            target_size: Target frame size (width, height)
            normalize: Whether to normalize pixel values
            mean: Mean values for normalization
            std: Standard deviation for normalization
            enhance_quality: Whether to enhance video quality
        """
        self.target_size = target_size
        self.normalize = normalize
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.enhance_quality = enhance_quality

    def preprocess(
        self,
        frame: np.ndarray,
        return_original_size: bool = False
    ) -> np.ndarray:
        """
        Preprocess a single frame

        Args:
            frame: Input frame (BGR format)
            return_original_size: Whether to return original size info

        Returns:
            Preprocessed frame
        """
        original_size = frame.shape[:2]

        # Enhance quality if enabled
        if self.enhance_quality:
            frame = self._enhance_quality(frame)

        # Resize
        frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)

        # Convert to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Normalize
        if self.normalize:
            frame = frame.astype(np.float32) / 255.0
            frame = (frame - self.mean) / self.std

        if return_original_size:
            return frame, original_size

        return frame

    def _enhance_quality(self, frame: np.ndarray) -> np.ndarray:
        """Enhance video quality"""
        # Denoise
        frame = cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)

        # Enhance contrast
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        return frame

    def denormalize(self, frame: np.ndarray) -> np.ndarray:
        """Denormalize frame for visualization"""
        if self.normalize:
            frame = frame * self.std + self.mean
            frame = (frame * 255.0).astype(np.uint8)

        # Convert back to BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        return frame


class DualCameraSync:
    """
    Synchronizes frames from helmet and vehicle cameras
    Ensures temporal alignment for accurate collision detection
    """

    def __init__(
        self,
        sync_method: str = "timestamp",
        max_delay: float = 0.1,
        buffer_size: int = 90
    ):
        """
        Initialize camera synchronizer

        Args:
            sync_method: Synchronization method (timestamp or frame_number)
            max_delay: Maximum acceptable delay between cameras (seconds)
            buffer_size: Frame buffer size
        """
        self.sync_method = sync_method
        self.max_delay = max_delay
        self.buffer_size = buffer_size

        # Frame buffers
        self.helmet_buffer = []
        self.vehicle_buffer = []

    def add_frame(
        self,
        camera_id: str,
        frame: np.ndarray,
        timestamp: float,
        frame_number: Optional[int] = None
    ):
        """
        Add frame to buffer

        Args:
            camera_id: Camera identifier (helmet_cam or vehicle_cam)
            frame: Frame data
            timestamp: Frame timestamp
            frame_number: Frame number (optional)
        """
        frame_data = {
            'frame': frame,
            'timestamp': timestamp,
            'frame_number': frame_number
        }

        if camera_id == 'helmet_cam':
            self.helmet_buffer.append(frame_data)
            if len(self.helmet_buffer) > self.buffer_size:
                self.helmet_buffer.pop(0)
        elif camera_id == 'vehicle_cam':
            self.vehicle_buffer.append(frame_data)
            if len(self.vehicle_buffer) > self.buffer_size:
                self.vehicle_buffer.pop(0)

    def get_synchronized_frames(self) -> Optional[Dict]:
        """
        Get synchronized frame pair

        Returns:
            Dictionary with helmet and vehicle frames, or None if not available
        """
        if not self.helmet_buffer or not self.vehicle_buffer:
            return None

        if self.sync_method == "timestamp":
            return self._sync_by_timestamp()
        elif self.sync_method == "frame_number":
            return self._sync_by_frame_number()
        else:
            logger.error(f"Unknown sync method: {self.sync_method}")
            return None

    def _sync_by_timestamp(self) -> Optional[Dict]:
        """Synchronize frames by timestamp"""
        # Get latest helmet frame
        helmet_frame = self.helmet_buffer[-1]
        helmet_ts = helmet_frame['timestamp']

        # Find closest vehicle frame
        min_diff = float('inf')
        best_match = None

        for vehicle_frame in self.vehicle_buffer:
            diff = abs(vehicle_frame['timestamp'] - helmet_ts)
            if diff < min_diff:
                min_diff = diff
                best_match = vehicle_frame

        # Check if delay is acceptable
        if best_match and min_diff <= self.max_delay:
            return {
                'helmet': helmet_frame,
                'vehicle': best_match,
                'sync_delay': min_diff
            }

        return None

    def _sync_by_frame_number(self) -> Optional[Dict]:
        """Synchronize frames by frame number"""
        # Get latest helmet frame
        helmet_frame = self.helmet_buffer[-1]
        helmet_fn = helmet_frame.get('frame_number')

        if helmet_fn is None:
            return None

        # Find matching vehicle frame
        for vehicle_frame in self.vehicle_buffer:
            vehicle_fn = vehicle_frame.get('frame_number')
            if vehicle_fn == helmet_fn:
                return {
                    'helmet': helmet_frame,
                    'vehicle': vehicle_frame,
                    'sync_delay': 0.0
                }

        return None

    def clear_buffers(self):
        """Clear frame buffers"""
        self.helmet_buffer.clear()
        self.vehicle_buffer.clear()
