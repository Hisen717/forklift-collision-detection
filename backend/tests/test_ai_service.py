"""
Test AI Service Interface
"""

import pytest
import numpy as np
import cv2
from app.services.ai_service import AIService, analyze_video, analyze_frame


class TestAIService:
    """Test AI Service"""

    def test_mock_video_analysis(self):
        """Test mock video analysis"""
        service = AIService(mode="mock")

        result = service.analyze_video(
            video_path="test_video.mp4",
            camera_id=1,
            options={'confidence_threshold': 0.7}
        )

        assert result['status'] == 'completed'
        assert 'collision_count' in result
        assert 'collisions' in result
        assert 'processing_time' in result

    def test_mock_frame_analysis(self):
        """Test mock frame analysis"""
        service = AIService(mode="mock")

        # Create test frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        result = service.analyze_frame(
            frame_data=frame,
            camera_id=1,
            timestamp=1234567890.0
        )

        assert 'detections' in result
        assert 'collision_risk' in result
        assert 'risk_level' in result
        assert result['camera_id'] == 1

    def test_convenience_functions(self):
        """Test convenience functions"""
        # Test analyze_video
        result = analyze_video("test.mp4", camera_id=1)
        assert result['status'] == 'completed'

        # Test analyze_frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = analyze_frame(frame, camera_id=1, timestamp=1234567890.0)
        assert 'detections' in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
