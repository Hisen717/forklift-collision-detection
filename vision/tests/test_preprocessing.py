"""
Unit Tests for Video Preprocessing
"""

import pytest
import numpy as np
import cv2
from vision.preprocessing import VideoPreprocessor, DualCameraSync


class TestVideoPreprocessor:
    """Test VideoPreprocessor"""

    def test_preprocessor_initialization(self):
        """Test preprocessor initialization"""
        preprocessor = VideoPreprocessor(
            target_size=(640, 640),
            normalize=True
        )
        assert preprocessor is not None
        assert preprocessor.target_size == (640, 640)

    def test_frame_preprocessing(self):
        """Test frame preprocessing"""
        preprocessor = VideoPreprocessor(
            target_size=(640, 640),
            normalize=True,
            enhance_quality=False
        )

        # Create test frame
        frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

        # Preprocess
        processed = preprocessor.preprocess(frame)

        # Check output shape
        assert processed.shape == (640, 640, 3)

        # Check normalization
        if preprocessor.normalize:
            assert processed.dtype == np.float32
            assert processed.min() >= -3.0  # Roughly normalized range
            assert processed.max() <= 3.0

    def test_denormalization(self):
        """Test denormalization"""
        preprocessor = VideoPreprocessor(normalize=True)

        # Create normalized frame
        frame = np.random.randn(640, 640, 3).astype(np.float32)

        # Denormalize
        denormalized = preprocessor.denormalize(frame)

        # Check output
        assert denormalized.dtype == np.uint8
        assert denormalized.min() >= 0
        assert denormalized.max() <= 255


class TestDualCameraSync:
    """Test DualCameraSync"""

    def test_sync_initialization(self):
        """Test sync initialization"""
        sync = DualCameraSync(
            sync_method="timestamp",
            max_delay=0.1
        )
        assert sync is not None
        assert sync.sync_method == "timestamp"

    def test_frame_buffering(self):
        """Test frame buffering"""
        sync = DualCameraSync(buffer_size=10)

        # Add frames
        for i in range(15):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            sync.add_frame('helmet_cam', frame, float(i) * 0.033)

        # Check buffer size limit
        assert len(sync.helmet_buffer) <= 10

    def test_timestamp_synchronization(self):
        """Test timestamp-based synchronization"""
        sync = DualCameraSync(
            sync_method="timestamp",
            max_delay=0.1
        )

        # Add synchronized frames
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        frame2 = np.zeros((480, 640, 3), dtype=np.uint8)

        sync.add_frame('helmet_cam', frame1, 1.0)
        sync.add_frame('vehicle_cam', frame2, 1.05)  # 50ms delay

        # Get synchronized frames
        synced = sync.get_synchronized_frames()

        assert synced is not None
        assert 'helmet' in synced
        assert 'vehicle' in synced
        assert synced['sync_delay'] <= 0.1

    def test_frame_number_synchronization(self):
        """Test frame number-based synchronization"""
        sync = DualCameraSync(sync_method="frame_number")

        # Add frames with frame numbers
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        frame2 = np.zeros((480, 640, 3), dtype=np.uint8)

        sync.add_frame('helmet_cam', frame1, 1.0, frame_number=100)
        sync.add_frame('vehicle_cam', frame2, 1.05, frame_number=100)

        # Get synchronized frames
        synced = sync.get_synchronized_frames()

        assert synced is not None
        assert synced['helmet']['frame_number'] == synced['vehicle']['frame_number']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
