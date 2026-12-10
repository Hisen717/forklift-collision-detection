"""
Unit Tests for Dual Camera Synchronization
Tests camera frame synchronization accuracy and timing
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add vision module to path
vision_path = Path(__file__).parent.parent.parent / "vision"
sys.path.insert(0, str(vision_path))

from vision.preprocessing.video_processor import DualCameraSync


class TestDualCameraSync:
    """Test dual camera synchronization"""

    @pytest.fixture
    def sync_manager(self):
        """Create synchronization manager"""
        return DualCameraSync(
            sync_method="timestamp",
            max_delay=0.1,
            buffer_size=30
        )

    def test_sync_initialization(self, sync_manager):
        """Test synchronization manager initializes correctly"""
        assert sync_manager is not None
        assert sync_manager.sync_method == "timestamp"
        assert sync_manager.max_delay == 0.1
        assert sync_manager.buffer_size == 30
        assert len(sync_manager.helmet_buffer) == 0
        assert len(sync_manager.vehicle_buffer) == 0

    def test_add_helmet_frame(self, sync_manager):
        """Test adding helmet camera frame"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)
        sync_manager.add_frame("helmet_cam", frame, 1.0, frame_number=1)

        assert len(sync_manager.helmet_buffer) == 1
        assert sync_manager.helmet_buffer[0]['timestamp'] == 1.0
        assert sync_manager.helmet_buffer[0]['frame_number'] == 1

    def test_add_vehicle_frame(self, sync_manager):
        """Test adding vehicle camera frame"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)
        sync_manager.add_frame("vehicle_cam", frame, 1.0, frame_number=1)

        assert len(sync_manager.vehicle_buffer) == 1
        assert sync_manager.vehicle_buffer[0]['timestamp'] == 1.0

    def test_buffer_size_limit(self, sync_manager):
        """Test buffer size is limited"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Add more frames than buffer size
        for i in range(50):
            sync_manager.add_frame("helmet_cam", frame, float(i))

        assert len(sync_manager.helmet_buffer) == sync_manager.buffer_size

    def test_sync_by_timestamp_perfect_match(self, sync_manager):
        """Test synchronization with perfectly matched timestamps"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Add frames with same timestamp
        sync_manager.add_frame("helmet_cam", frame, 1.0)
        sync_manager.add_frame("vehicle_cam", frame, 1.0)

        result = sync_manager.get_synchronized_frames()

        assert result is not None
        assert 'helmet' in result
        assert 'vehicle' in result
        assert 'sync_delay' in result
        assert result['sync_delay'] == 0.0

    def test_sync_by_timestamp_close_match(self, sync_manager):
        """Test synchronization with close timestamps"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Add frames with slightly different timestamps
        sync_manager.add_frame("helmet_cam", frame, 1.0)
        sync_manager.add_frame("vehicle_cam", frame, 1.05)  # 50ms difference

        result = sync_manager.get_synchronized_frames()

        assert result is not None
        assert result['sync_delay'] <= sync_manager.max_delay

    def test_sync_by_timestamp_too_far(self, sync_manager):
        """Test synchronization fails when timestamps too far apart"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Add frames with timestamps beyond max_delay
        sync_manager.add_frame("helmet_cam", frame, 1.0)
        sync_manager.add_frame("vehicle_cam", frame, 1.5)  # 500ms difference

        result = sync_manager.get_synchronized_frames()

        # Should fail to sync due to large delay
        assert result is None

    def test_sync_by_timestamp_finds_closest(self, sync_manager):
        """Test synchronization finds closest matching frame"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Add helmet frame
        sync_manager.add_frame("helmet_cam", frame, 1.0)

        # Add multiple vehicle frames
        sync_manager.add_frame("vehicle_cam", frame, 0.9)
        sync_manager.add_frame("vehicle_cam", frame, 1.02)  # Closest
        sync_manager.add_frame("vehicle_cam", frame, 1.08)

        result = sync_manager.get_synchronized_frames()

        assert result is not None
        # Should match with 1.02 timestamp (closest)
        assert abs(result['vehicle']['timestamp'] - 1.02) < 0.01

    def test_sync_by_frame_number(self):
        """Test synchronization by frame number"""
        sync_manager = DualCameraSync(sync_method="frame_number")
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Add frames with matching frame numbers
        sync_manager.add_frame("helmet_cam", frame, 1.0, frame_number=10)
        sync_manager.add_frame("vehicle_cam", frame, 1.05, frame_number=10)

        result = sync_manager.get_synchronized_frames()

        assert result is not None
        assert result['helmet']['frame_number'] == 10
        assert result['vehicle']['frame_number'] == 10

    def test_sync_by_frame_number_no_match(self):
        """Test synchronization fails with non-matching frame numbers"""
        sync_manager = DualCameraSync(sync_method="frame_number")
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Add frames with different frame numbers
        sync_manager.add_frame("helmet_cam", frame, 1.0, frame_number=10)
        sync_manager.add_frame("vehicle_cam", frame, 1.0, frame_number=11)

        result = sync_manager.get_synchronized_frames()

        assert result is None

    def test_sync_empty_buffers(self, sync_manager):
        """Test synchronization with empty buffers"""
        result = sync_manager.get_synchronized_frames()
        assert result is None

    def test_sync_one_buffer_empty(self, sync_manager):
        """Test synchronization with one empty buffer"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)
        sync_manager.add_frame("helmet_cam", frame, 1.0)

        result = sync_manager.get_synchronized_frames()
        assert result is None

    def test_clear_buffers(self, sync_manager):
        """Test clearing frame buffers"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        sync_manager.add_frame("helmet_cam", frame, 1.0)
        sync_manager.add_frame("vehicle_cam", frame, 1.0)

        assert len(sync_manager.helmet_buffer) > 0
        assert len(sync_manager.vehicle_buffer) > 0

        sync_manager.clear_buffers()

        assert len(sync_manager.helmet_buffer) == 0
        assert len(sync_manager.vehicle_buffer) == 0

    def test_sync_precision_under_10ms(self, sync_manager):
        """Test synchronization precision is under 10ms"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Test multiple synchronizations
        delays = []
        for i in range(100):
            sync_manager.clear_buffers()

            # Simulate slight timing differences (< 10ms)
            helmet_ts = float(i)
            vehicle_ts = helmet_ts + np.random.uniform(0, 0.01)  # 0-10ms

            sync_manager.add_frame("helmet_cam", frame, helmet_ts)
            sync_manager.add_frame("vehicle_cam", frame, vehicle_ts)

            result = sync_manager.get_synchronized_frames()
            if result:
                delays.append(result['sync_delay'])

        # Check that most delays are under 10ms
        avg_delay = np.mean(delays)
        max_delay = np.max(delays)

        assert avg_delay < 0.01, f"Average delay {avg_delay*1000:.2f}ms exceeds 10ms"
        assert max_delay < 0.1, f"Max delay {max_delay*1000:.2f}ms exceeds 100ms"

    def test_sync_with_dropped_frames(self, sync_manager):
        """Test synchronization handles dropped frames"""
        frame = np.zeros((640, 480, 3), dtype=np.uint8)

        # Simulate dropped frames (missing frame numbers)
        sync_manager.add_frame("helmet_cam", frame, 1.0, frame_number=1)
        sync_manager.add_frame("helmet_cam", frame, 1.033, frame_number=2)
        # Frame 3 dropped
        sync_manager.add_frame("helmet_cam", frame, 1.1, frame_number=4)

        sync_manager.add_frame("vehicle_cam", frame, 1.0, frame_number=1)
        sync_manager.add_frame("vehicle_cam", frame, 1.033, frame_number=2)
        sync_manager.add_frame("vehicle_cam", frame, 1.066, frame_number=3)
        sync_manager.add_frame("vehicle_cam", frame, 1.1, frame_number=4)

        # Should still be able to sync available frames
        result = sync_manager.get_synchronized_frames()
        assert result is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
