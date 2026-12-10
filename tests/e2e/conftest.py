import pytest
import subprocess
import time

@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Setup test environment before E2E tests"""
    # Start backend server
    # backend_process = subprocess.Popen(["python", "backend/main.py"])

    # Start frontend server
    # frontend_process = subprocess.Popen(["npm", "start"], cwd="frontend")

    # Wait for services to be ready
    time.sleep(5)

    yield

    # Cleanup
    # backend_process.terminate()
    # frontend_process.terminate()
    pass
