"""
Quick Start Script for Integration Testing
Runs all integration tests in sequence
"""

import os
import sys
import subprocess
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(cmd, description):
    """Run command and log output"""
    logger.info(f"Running: {description}")
    logger.info(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        logger.info(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ {description} failed")
        logger.error(f"Error: {e.stderr}")
        return False


def main():
    project_root = Path(__file__).parent.parent
    integration_dir = Path(__file__).parent

    # Check if backend is running with retry logic
    import requests
    backend_running = False
    max_retries = 30  # 30 seconds total
    retry_interval = 1  # 1 second between retries

    logger.info("Checking backend availability...")
    for attempt in range(max_retries):
        try:
            response = requests.get("http://localhost:8000/health", timeout=5)
            if response.status_code == 200:
                backend_running = True
                logger.info(f"✅ Backend is running (attempt {attempt + 1})")
                break
        except requests.exceptions.RequestException:
            if attempt < max_retries - 1:
                logger.info(f"Backend not ready, retrying... ({attempt + 1}/{max_retries})")
                time.sleep(retry_interval)
            else:
                logger.error("Backend connection timeout")

    if not backend_running:
        logger.warning("⚠️  Backend is not running. Please start it first:")
        logger.warning("   cd backend && uvicorn app.main:app --reload")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Starting Integration Test Suite")
    logger.info("=" * 60)

    # Test configuration
    weights_path = project_root / "vision" / "weights" / "detector_best.pt"
    test_image = project_root / "test_data" / "sample.jpg"
    test_video = project_root / "test_data" / "sample.mp4"
    output_dir = project_root / "test_results"

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check test files
    if not weights_path.exists():
        logger.warning(f"⚠️  Model weights not found: {weights_path}")
        logger.warning("   Please update model first using update_model.py")

    if not test_image.exists():
        logger.warning(f"⚠️  Test image not found: {test_image}")
        logger.warning("   Creating dummy test image...")
        # Create dummy image
        import cv2
        import numpy as np
        test_image.parent.mkdir(parents=True, exist_ok=True)
        dummy_img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        cv2.imwrite(str(test_image), dummy_img)

    # Run tests
    tests = []

    # 1. Inference test
    if weights_path.exists():
        tests.append({
            "name": "Inference Performance Test",
            "cmd": [
                sys.executable,
                str(integration_dir / "test_inference.py"),
                "--weights", str(weights_path),
                "--image", str(test_image),
                "--device", "cuda",
                "--output", str(output_dir / "inference_report.md")
            ]
        })

    # 2. E2E test
    tests.append({
        "name": "End-to-End Integration Test",
        "cmd": [
            sys.executable,
            str(integration_dir / "test_e2e.py"),
            "--backend-url", "http://localhost:8000",
            "--image", str(test_image),
            "--output", str(output_dir / "e2e_report.md")
        ]
    })

    # 3. Performance test
    tests.append({
        "name": "Performance & Load Test",
        "cmd": [
            sys.executable,
            str(integration_dir / "test_performance.py"),
            "--backend-url", "http://localhost:8000",
            "--image", str(test_image),
            "--concurrent", "10",
            "--requests", "50",
            "--cameras", "5",
            "--duration", "30",
            "--output", str(output_dir / "performance_report.md")
        ]
    })

    # Run all tests
    results = []
    for test in tests:
        success = run_command(test["cmd"], test["name"])
        results.append({"name": test["name"], "success": success})
        print()

    # Summary
    logger.info("=" * 60)
    logger.info("Test Summary")
    logger.info("=" * 60)

    passed = sum(1 for r in results if r["success"])
    total = len(results)

    for result in results:
        status = "✅ PASS" if result["success"] else "❌ FAIL"
        logger.info(f"{status}: {result['name']}")

    logger.info(f"\nTotal: {passed}/{total} tests passed")
    logger.info(f"\nReports saved to: {output_dir}")

    if passed == total:
        logger.info("\n🎉 All tests passed!")
        return 0
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
