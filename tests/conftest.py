import pytest
import sys
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_path))

@pytest.fixture
def mock_camera_feed():
    """Mock camera feed for testing"""
    return {
        "frame": None,
        "timestamp": 0,
        "camera_id": "test_camera"
    }

@pytest.fixture
def mock_detection_result():
    """Mock detection result"""
    return {
        "objects": [
            {"class": "person", "confidence": 0.95, "bbox": [100, 100, 200, 200]},
            {"class": "forklift", "confidence": 0.92, "bbox": [300, 150, 450, 350]}
        ],
        "collision_risk": 0.75
    }
