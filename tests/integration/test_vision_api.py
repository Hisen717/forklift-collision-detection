"""
Integration Tests for Vision API
Tests REST API endpoints and functionality
"""

import pytest
import requests
import numpy as np
import cv2
import io
import sys
from pathlib import Path

# Add vision module to path
vision_path = Path(__file__).parent.parent.parent / "vision"
sys.path.insert(0, str(vision_path))

BASE_URL = "http://localhost:8000"


class TestVisionAPI:
    """Test Vision API endpoints"""

    @pytest.fixture
    def mock_image(self):
        """Create mock image for testing"""
        img = np.zeros((640, 480, 3), dtype=np.uint8)
        cv2.rectangle(img, (100, 100), (300, 400), (0, 165, 255), -1)
        _, buffer = cv2.imencode('.jpg', img)
        return io.BytesIO(buffer.tobytes())

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_health_check(self):
        """Test health check endpoint"""
        response = requests.get(f"{BASE_URL}/health")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "service_running" in data
        assert data["status"] == "healthy"

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_root_endpoint(self):
        """Test root endpoint"""
        response = requests.get(f"{BASE_URL}/")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_stats_endpoint(self):
        """Test statistics endpoint"""
        response = requests.get(f"{BASE_URL}/stats")

        assert response.status_code == 200
        data = response.json()
        assert "running" in data
        assert "input_queue_size" in data
        assert "output_queue_size" in data
        assert "active_tracks" in data
        assert "total_collisions" in data

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_process_frame_endpoint(self, mock_image):
        """Test frame processing endpoint"""
        files = {"file": ("test.jpg", mock_image, "image/jpeg")}
        params = {"camera_id": "helmet_cam"}

        response = requests.post(
            f"{BASE_URL}/inference/frame",
            files=files,
            params=params
        )

        assert response.status_code == 200
        data = response.json()

        # Check response structure
        assert "timestamp" in data
        assert "frame_id" in data
        assert "detections" in data
        assert "collisions" in data
        assert "classifications" in data
        assert "processing_time" in data

        # Check detections structure
        if len(data["detections"]) > 0:
            detection = data["detections"][0]
            assert "class_id" in detection
            assert "class_name" in detection
            assert "confidence" in detection
            assert "bbox" in detection
            assert "center" in detection

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_process_frame_invalid_image(self):
        """Test frame processing with invalid image"""
        files = {"file": ("test.txt", io.BytesIO(b"not an image"), "text/plain")}

        response = requests.post(
            f"{BASE_URL}/inference/frame",
            files=files
        )

        assert response.status_code == 400

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_process_frame_with_timestamp(self, mock_image):
        """Test frame processing with custom timestamp"""
        files = {"file": ("test.jpg", mock_image, "image/jpeg")}
        params = {
            "camera_id": "helmet_cam",
            "timestamp": 1234567890.0
        }

        response = requests.post(
            f"{BASE_URL}/inference/frame",
            files=files,
            params=params
        )

        assert response.status_code == 200
        data = response.json()
        assert abs(data["timestamp"] - 1234567890.0) < 1.0

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_process_multiple_frames(self, mock_image):
        """Test processing multiple frames sequentially"""
        results = []

        for i in range(5):
            mock_image.seek(0)  # Reset buffer
            files = {"file": ("test.jpg", mock_image, "image/jpeg")}
            params = {"camera_id": "helmet_cam"}

            response = requests.post(
                f"{BASE_URL}/inference/frame",
                files=files,
                params=params
            )

            assert response.status_code == 200
            results.append(response.json())

        assert len(results) == 5

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_api_response_time(self, mock_image):
        """Test API response time is acceptable"""
        import time

        times = []
        for _ in range(10):
            mock_image.seek(0)
            files = {"file": ("test.jpg", mock_image, "image/jpeg")}

            start = time.time()
            response = requests.post(f"{BASE_URL}/inference/frame", files=files)
            elapsed = (time.time() - start) * 1000  # Convert to ms

            assert response.status_code == 200
            times.append(elapsed)

        avg_time = np.mean(times)
        p95_time = np.percentile(times, 95)

        # API should respond within reasonable time (including network)
        assert avg_time < 100.0, f"Average response time {avg_time:.2f}ms too high"
        assert p95_time < 200.0, f"P95 response time {p95_time:.2f}ms too high"

    @pytest.mark.integration
    @pytest.mark.skip(reason="Not yet implemented")
    def test_video_processing_endpoint(self):
        """Test video processing endpoint"""
        # TODO: Implement when video processing is available
        response = requests.post(f"{BASE_URL}/inference/video")
        assert response.status_code == 501  # Not implemented

    @pytest.mark.integration
    @pytest.mark.skip(reason="Not yet implemented")
    def test_stream_start_endpoint(self):
        """Test stream start endpoint"""
        response = requests.post(
            f"{BASE_URL}/inference/stream/start",
            params={"camera_id": "helmet_cam"}
        )
        assert response.status_code == 501  # Not implemented

    @pytest.mark.integration
    @pytest.mark.skip(reason="Not yet implemented")
    def test_stream_stop_endpoint(self):
        """Test stream stop endpoint"""
        response = requests.post(
            f"{BASE_URL}/inference/stream/stop",
            params={"session_id": "test_session"}
        )
        assert response.status_code == 501  # Not implemented


class TestAPIErrorHandling:
    """Test API error handling"""

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_missing_file_parameter(self):
        """Test API handles missing file parameter"""
        response = requests.post(f"{BASE_URL}/inference/frame")
        assert response.status_code == 422  # Unprocessable entity

    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires running API server")
    def test_invalid_camera_id(self):
        """Test API handles invalid camera ID"""
        img = np.zeros((640, 480, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', img)
        files = {"file": ("test.jpg", io.BytesIO(buffer.tobytes()), "image/jpeg")}
        params = {"camera_id": "invalid_camera"}

        response = requests.post(
            f"{BASE_URL}/inference/frame",
            files=files,
            params=params
        )

        # Should still process but may log warning
        assert response.status_code in [200, 400]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
