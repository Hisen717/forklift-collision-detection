"""
Inference Testing Script
Tests model inference performance, accuracy, and latency
"""

import os
import sys
import time
import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from vision.models import ForkliftDetector
from vision.inference import InferenceService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InferenceTest:
    """Test suite for model inference"""

    def __init__(self, weights_path: str, device: str = "cuda"):
        self.weights_path = weights_path
        self.device = device
        self.detector = None
        self.results = {
            "single_image": {},
            "batch": {},
            "performance": {}
        }

    def setup(self):
        """Initialize detector"""
        logger.info(f"Loading model from {self.weights_path}")
        self.detector = ForkliftDetector(
            model_path=self.weights_path,
            confidence_threshold=0.5,
            device=self.device
        )
        logger.info("Model loaded successfully")

    def test_single_image(self, image_path: str) -> Dict:
        """Test single image inference"""
        logger.info(f"Testing single image: {image_path}")

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return {}

        # Warm-up
        for _ in range(3):
            _ = self.detector.detect(image, 0.0)

        # Measure inference time
        times = []
        num_runs = 10

        for i in range(num_runs):
            start = time.time()
            detections = self.detector.detect(image, float(i))
            elapsed = time.time() - start
            times.append(elapsed)

        avg_time = np.mean(times)
        fps = 1.0 / avg_time

        result = {
            "image_path": image_path,
            "image_size": image.shape[:2],
            "num_detections": len(detections),
            "avg_inference_time": round(avg_time * 1000, 2),  # ms
            "fps": round(fps, 2),
            "detections": [
                {
                    "class": d.class_name,
                    "confidence": round(d.confidence, 2),
                    "bbox": [round(x, 1) for x in d.bbox]
                }
                for d in detections[:5]  # First 5
            ]
        }

        self.results["single_image"] = result
        logger.info(f"Single image test: {fps:.2f} FPS, {len(detections)} detections")

        return result

    def test_batch_inference(self, image_dir: str, batch_size: int = 4) -> Dict:
        """Test batch inference"""
        logger.info(f"Testing batch inference from {image_dir}")

        # Load images
        image_files = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
        if not image_files:
            logger.warning(f"No images found in {image_dir}")
            return {}

        images = []
        for img_file in image_files[:batch_size]:
            img = cv2.imread(str(img_file))
            if img is not None:
                images.append(img)

        if not images:
            logger.error("Failed to load any images")
            return {}

        # Test batch processing
        timestamps = [float(i) for i in range(len(images))]

        start = time.time()
        batch_results = self.detector.detect_batch(images, timestamps)
        elapsed = time.time() - start

        total_detections = sum(len(dets) for dets in batch_results)
        avg_time_per_image = elapsed / len(images)
        fps = len(images) / elapsed

        result = {
            "num_images": len(images),
            "batch_size": batch_size,
            "total_time": round(elapsed, 3),
            "avg_time_per_image": round(avg_time_per_image * 1000, 2),  # ms
            "fps": round(fps, 2),
            "total_detections": total_detections,
            "avg_detections_per_image": round(total_detections / len(images), 2)
        }

        self.results["batch"] = result
        logger.info(f"Batch test: {fps:.2f} FPS, {total_detections} total detections")

        return result

    def test_performance_metrics(self, test_video: str = None) -> Dict:
        """Test performance metrics (FPS, latency, memory)"""
        logger.info("Testing performance metrics")

        if test_video and os.path.exists(test_video):
            cap = cv2.VideoCapture(test_video)
        else:
            # Generate synthetic frames
            logger.info("Using synthetic frames for testing")
            cap = None

        times = []
        num_frames = 100

        for i in range(num_frames):
            if cap:
                ret, frame = cap.read()
                if not ret:
                    break
            else:
                # Synthetic frame
                frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

            start = time.time()
            detections = self.detector.detect(frame, float(i))
            elapsed = time.time() - start
            times.append(elapsed)

        if cap:
            cap.release()

        # Calculate metrics
        times = np.array(times)
        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        p95_time = np.percentile(times, 95)
        p99_time = np.percentile(times, 99)

        result = {
            "num_frames": len(times),
            "avg_fps": round(1.0 / avg_time, 2),
            "avg_latency_ms": round(avg_time * 1000, 2),
            "std_latency_ms": round(std_time * 1000, 2),
            "min_latency_ms": round(min_time * 1000, 2),
            "max_latency_ms": round(max_time * 1000, 2),
            "p95_latency_ms": round(p95_time * 1000, 2),
            "p99_latency_ms": round(p99_time * 1000, 2)
        }

        self.results["performance"] = result
        logger.info(f"Performance: {result['avg_fps']} FPS, {result['avg_latency_ms']} ms avg latency")

        return result

    def save_results(self, output_path: str):
        """Save test results to JSON"""
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        logger.info(f"Results saved to {output_path}")

    def generate_report(self, output_path: str):
        """Generate markdown report"""
        report = f"""# Inference Test Report

## Test Configuration
- Model: {self.weights_path}
- Device: {self.device}
- Test Date: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Single Image Inference
"""
        if "single_image" in self.results and self.results["single_image"]:
            r = self.results["single_image"]
            report += f"""
- Image Size: {r.get('image_size', 'N/A')}
- Inference Time: {r.get('avg_inference_time', 0)} ms
- FPS: {r.get('fps', 0)}
- Detections: {r.get('num_detections', 0)}
"""

        report += "\n## Batch Inference\n"
        if "batch" in self.results and self.results["batch"]:
            r = self.results["batch"]
            report += f"""
- Batch Size: {r.get('batch_size', 0)}
- Total Images: {r.get('num_images', 0)}
- Avg Time per Image: {r.get('avg_time_per_image', 0)} ms
- Batch FPS: {r.get('fps', 0)}
- Total Detections: {r.get('total_detections', 0)}
"""

        report += "\n## Performance Metrics\n"
        if "performance" in self.results and self.results["performance"]:
            r = self.results["performance"]
            report += f"""
- Average FPS: {r.get('avg_fps', 0)}
- Average Latency: {r.get('avg_latency_ms', 0)} ms
- P95 Latency: {r.get('p95_latency_ms', 0)} ms
- P99 Latency: {r.get('p99_latency_ms', 0)} ms
- Min Latency: {r.get('min_latency_ms', 0)} ms
- Max Latency: {r.get('max_latency_ms', 0)} ms

## Performance Assessment

"""
            avg_fps = r.get('avg_fps', 0)
            if avg_fps >= 30:
                report += "✅ **PASS**: FPS >= 30 (Real-time capable)\n"
            else:
                report += f"❌ **FAIL**: FPS = {avg_fps} < 30 (Below real-time)\n"

            avg_latency = r.get('avg_latency_ms', 0)
            if avg_latency <= 200:
                report += "✅ **PASS**: Avg latency <= 200ms\n"
            else:
                report += f"❌ **FAIL**: Avg latency = {avg_latency}ms > 200ms\n"

        with open(output_path, 'w') as f:
            f.write(report)
        logger.info(f"Report saved to {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test model inference")
    parser.add_argument("--weights", required=True, help="Path to model weights")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--image", help="Test image path")
    parser.add_argument("--image-dir", help="Test image directory for batch")
    parser.add_argument("--video", help="Test video path")
    parser.add_argument("--output", default="test_results/inference_report.md", help="Output report path")

    args = parser.parse_args()

    # Create tester
    tester = InferenceTest(args.weights, args.device)
    tester.setup()

    # Run tests
    if args.image:
        tester.test_single_image(args.image)

    if args.image_dir:
        tester.test_batch_inference(args.image_dir)

    tester.test_performance_metrics(args.video)

    # Save results
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "inference_results.json"
    tester.save_results(str(json_path))
    tester.generate_report(args.output)

    logger.info("Inference testing completed")


if __name__ == "__main__":
    main()
