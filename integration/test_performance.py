"""
Performance Testing Script
Tests system performance under load (concurrency, stress testing)
"""

import os
import sys
import time
import asyncio
import aiohttp
import logging
from pathlib import Path
from typing import List, Dict
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import psutil
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PerformanceTest:
    """Performance and load testing suite"""

    def __init__(self, backend_url: str = "http://localhost:8000"):
        self.backend_url = backend_url
        self.results = {
            "concurrent_requests": {},
            "stress_test": {},
            "resource_usage": {}
        }

    async def test_concurrent_requests(
        self,
        test_image: str,
        num_concurrent: int = 10,
        num_requests: int = 100
    ) -> Dict:
        """Test concurrent API requests"""
        logger.info(f"Testing {num_requests} requests with {num_concurrent} concurrent connections")

        if not os.path.exists(test_image):
            logger.error(f"Test image not found: {test_image}")
            return {}

        # Read image data
        with open(test_image, 'rb') as f:
            image_data = f.read()

        async def send_request(session, request_id):
            """Send single request"""
            data = aiohttp.FormData()
            data.add_field('frame', image_data, filename='test.jpg')
            data.add_field('camera_id', str(1))
            data.add_field('timestamp', str(time.time()))

            start = time.time()
            try:
                async with session.post(
                    f"{self.backend_url}/api/detection/frame",
                    data=data,
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as response:
                    result = await response.json()
                    elapsed = time.time() - start
                    return {
                        "request_id": request_id,
                        "status": response.status,
                        "elapsed": elapsed,
                        "success": response.status == 200
                    }
            except Exception as e:
                elapsed = time.time() - start
                return {
                    "request_id": request_id,
                    "status": 0,
                    "elapsed": elapsed,
                    "success": False,
                    "error": str(e)
                }

        # Run concurrent requests
        start_time = time.time()
        results = []

        connector = aiohttp.TCPConnector(limit=num_concurrent)
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = []
            for i in range(num_requests):
                task = send_request(session, i)
                tasks.append(task)

            results = await asyncio.gather(*tasks)

        total_time = time.time() - start_time

        # Analyze results
        successful = sum(1 for r in results if r['success'])
        failed = num_requests - successful
        response_times = [r['elapsed'] for r in results if r['success']]

        if response_times:
            avg_response = np.mean(response_times)
            p50_response = np.percentile(response_times, 50)
            p95_response = np.percentile(response_times, 95)
            p99_response = np.percentile(response_times, 99)
            max_response = np.max(response_times)
        else:
            avg_response = p50_response = p95_response = p99_response = max_response = 0

        throughput = successful / total_time

        result = {
            "num_requests": num_requests,
            "num_concurrent": num_concurrent,
            "total_time": round(total_time, 2),
            "successful": successful,
            "failed": failed,
            "success_rate": round(successful / num_requests * 100, 2),
            "throughput": round(throughput, 2),
            "avg_response_time": round(avg_response * 1000, 2),
            "p50_response_time": round(p50_response * 1000, 2),
            "p95_response_time": round(p95_response * 1000, 2),
            "p99_response_time": round(p99_response * 1000, 2),
            "max_response_time": round(max_response * 1000, 2)
        }

        self.results["concurrent_requests"] = result
        logger.info(f"Concurrent test: {throughput:.2f} req/s, {successful}/{num_requests} successful")

        return result

    def test_multi_camera_simulation(
        self,
        test_image: str,
        num_cameras: int = 10,
        duration: int = 60
    ) -> Dict:
        """Simulate multiple cameras sending frames"""
        logger.info(f"Simulating {num_cameras} cameras for {duration} seconds")

        if not os.path.exists(test_image):
            logger.error(f"Test image not found: {test_image}")
            return {}

        def camera_worker(camera_id: int, stop_event):
            """Worker for single camera"""
            import requests

            frame_count = 0
            errors = 0

            with open(test_image, 'rb') as f:
                image_data = f.read()

            while not stop_event.is_set():
                try:
                    files = {'frame': image_data}
                    data = {
                        'camera_id': camera_id,
                        'timestamp': time.time()
                    }

                    response = requests.post(
                        f"{self.backend_url}/api/detection/frame",
                        files=files,
                        data=data,
                        timeout=5
                    )

                    if response.status_code == 200:
                        frame_count += 1
                    else:
                        errors += 1

                    time.sleep(0.1)  # 10 FPS per camera

                except Exception as e:
                    errors += 1
                    time.sleep(1)

            return {"camera_id": camera_id, "frames": frame_count, "errors": errors}

        # Run simulation
        from threading import Event
        stop_event = Event()

        with ThreadPoolExecutor(max_workers=num_cameras) as executor:
            futures = [
                executor.submit(camera_worker, i, stop_event)
                for i in range(num_cameras)
            ]

            # Run for specified duration
            time.sleep(duration)
            stop_event.set()

            # Collect results
            camera_results = [f.result() for f in futures]

        total_frames = sum(r['frames'] for r in camera_results)
        total_errors = sum(r['errors'] for r in camera_results)
        avg_fps_per_camera = total_frames / num_cameras / duration

        result = {
            "num_cameras": num_cameras,
            "duration": duration,
            "total_frames": total_frames,
            "total_errors": total_errors,
            "avg_fps_per_camera": round(avg_fps_per_camera, 2),
            "total_throughput": round(total_frames / duration, 2),
            "error_rate": round(total_errors / (total_frames + total_errors) * 100, 2) if total_frames + total_errors > 0 else 0
        }

        self.results["stress_test"] = result
        logger.info(f"Multi-camera test: {result['total_throughput']:.2f} frames/s total")

        return result

    def monitor_resource_usage(self, duration: int = 60) -> Dict:
        """Monitor system resource usage"""
        logger.info(f"Monitoring resource usage for {duration} seconds")

        cpu_samples = []
        memory_samples = []
        start_time = time.time()

        while time.time() - start_time < duration:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()

            cpu_samples.append(cpu_percent)
            memory_samples.append(memory.percent)

            time.sleep(1)

        result = {
            "duration": duration,
            "cpu": {
                "avg": round(np.mean(cpu_samples), 2),
                "max": round(np.max(cpu_samples), 2),
                "min": round(np.min(cpu_samples), 2)
            },
            "memory": {
                "avg": round(np.mean(memory_samples), 2),
                "max": round(np.max(memory_samples), 2),
                "min": round(np.min(memory_samples), 2)
            }
        }

        self.results["resource_usage"] = result
        logger.info(f"Resource usage - CPU: {result['cpu']['avg']}%, Memory: {result['memory']['avg']}%")

        return result

    def generate_report(self, output_path: str):
        """Generate performance test report"""
        report = f"""# Performance Test Report

## Test Configuration
- Backend URL: {self.backend_url}
- Test Date: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Concurrent Requests Test
"""
        if "concurrent_requests" in self.results and self.results["concurrent_requests"]:
            r = self.results["concurrent_requests"]
            report += f"""
- Total Requests: {r.get('num_requests', 0)}
- Concurrent Connections: {r.get('num_concurrent', 0)}
- Success Rate: {r.get('success_rate', 0)}%
- Throughput: {r.get('throughput', 0)} req/s
- Avg Response Time: {r.get('avg_response_time', 0)} ms
- P95 Response Time: {r.get('p95_response_time', 0)} ms
- P99 Response Time: {r.get('p99_response_time', 0)} ms
"""

        report += "\n## Multi-Camera Stress Test\n"
        if "stress_test" in self.results and self.results["stress_test"]:
            r = self.results["stress_test"]
            report += f"""
- Number of Cameras: {r.get('num_cameras', 0)}
- Test Duration: {r.get('duration', 0)}s
- Total Frames Processed: {r.get('total_frames', 0)}
- Total Throughput: {r.get('total_throughput', 0)} frames/s
- Avg FPS per Camera: {r.get('avg_fps_per_camera', 0)}
- Error Rate: {r.get('error_rate', 0)}%
"""

        report += "\n## Resource Usage\n"
        if "resource_usage" in self.results and self.results["resource_usage"]:
            r = self.results["resource_usage"]
            report += f"""
- CPU Usage: Avg {r['cpu']['avg']}%, Max {r['cpu']['max']}%
- Memory Usage: Avg {r['memory']['avg']}%, Max {r['memory']['max']}%
"""

        report += "\n## Performance Assessment\n\n"

        # Check concurrent test
        if "concurrent_requests" in self.results:
            r = self.results["concurrent_requests"]
            if r.get('success_rate', 0) >= 95:
                report += "✅ **PASS**: Success rate >= 95%\n"
            else:
                report += f"❌ **FAIL**: Success rate = {r.get('success_rate', 0)}% < 95%\n"

            if r.get('p95_response_time', 0) <= 200:
                report += "✅ **PASS**: P95 response time <= 200ms\n"
            else:
                report += f"❌ **FAIL**: P95 response time = {r.get('p95_response_time', 0)}ms > 200ms\n"

        # Check stress test
        if "stress_test" in self.results:
            r = self.results["stress_test"]
            if r.get('num_cameras', 0) >= 10 and r.get('error_rate', 100) < 5:
                report += "✅ **PASS**: Supports 10+ concurrent cameras with <5% error rate\n"
            else:
                report += f"❌ **FAIL**: Error rate = {r.get('error_rate', 0)}% with {r.get('num_cameras', 0)} cameras\n"

        with open(output_path, 'w') as f:
            f.write(report)

        # Save JSON
        json_path = Path(output_path).parent / "performance_results.json"
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        logger.info(f"Report saved to {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Performance testing")
    parser.add_argument("--backend-url", default="http://localhost:8000")
    parser.add_argument("--image", required=True, help="Test image path")
    parser.add_argument("--concurrent", type=int, default=10, help="Concurrent connections")
    parser.add_argument("--requests", type=int, default=100, help="Total requests")
    parser.add_argument("--cameras", type=int, default=10, help="Number of cameras to simulate")
    parser.add_argument("--duration", type=int, default=60, help="Test duration in seconds")
    parser.add_argument("--output", default="test_results/performance_report.md")

    args = parser.parse_args()

    tester = PerformanceTest(args.backend_url)

    # Run concurrent test
    asyncio.run(tester.test_concurrent_requests(
        args.image,
        args.concurrent,
        args.requests
    ))

    # Run multi-camera simulation
    tester.test_multi_camera_simulation(
        args.image,
        args.cameras,
        args.duration
    )

    # Monitor resources
    tester.monitor_resource_usage(30)

    # Generate report
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    tester.generate_report(args.output)

    logger.info("Performance testing completed")


if __name__ == "__main__":
    main()
