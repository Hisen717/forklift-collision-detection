"""
Performance Testing Script
Test and benchmark inference performance
"""

import time
import logging
import argparse
from pathlib import Path
import numpy as np
import cv2
from typing import List, Dict

from engine import OptimizedInferenceEngine
from batch_processor import BatchProcessor
from async_pipeline import AsyncInferencePipeline
from performance_monitor import PerformanceMonitor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_test_frames(num_frames: int = 100, size: tuple = (640, 640)) -> List[np.ndarray]:
    """Generate synthetic test frames"""
    frames = []
    for i in range(num_frames):
        frame = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        frames.append(frame)
    return frames


def test_single_frame_inference(engine: OptimizedInferenceEngine, num_frames: int = 100):
    """Test single frame inference performance"""
    logger.info("=" * 60)
    logger.info("Testing Single Frame Inference")
    logger.info("=" * 60)

    frames = generate_test_frames(num_frames)
    monitor = PerformanceMonitor()

    start_time = time.time()

    for i, frame in enumerate(frames):
        result = engine.infer(frame, timestamp=float(i))
        monitor.record_inference(result['inference_time'])

    total_time = time.time() - start_time

    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Throughput: {num_frames/total_time:.2f} fps")
    monitor.print_report()

    return monitor.get_stats()


def test_batch_inference(engine: OptimizedInferenceEngine, num_frames: int = 100, batch_size: int = 8):
    """Test batch inference performance"""
    logger.info("=" * 60)
    logger.info("Testing Batch Inference")
    logger.info("=" * 60)

    frames = generate_test_frames(num_frames)
    timestamps = [float(i) for i in range(num_frames)]

    start_time = time.time()

    results = engine.infer_batch(frames, timestamps)

    total_time = time.time() - start_time

    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Throughput: {num_frames/total_time:.2f} fps")
    logger.info(f"Avg per frame: {total_time/num_frames*1000:.2f} ms")

    return {
        'total_time': total_time,
        'throughput': num_frames / total_time,
        'avg_per_frame': total_time / num_frames
    }


def test_async_pipeline(engine: OptimizedInferenceEngine, num_frames: int = 100):
    """Test async pipeline performance"""
    logger.info("=" * 60)
    logger.info("Testing Async Pipeline")
    logger.info("=" * 60)

    frames = generate_test_frames(num_frames)
    pipeline = AsyncInferencePipeline(engine, max_queue_size=32, num_workers=2)
    pipeline.start()

    start_time = time.time()

    # Submit frames
    for i, frame in enumerate(frames):
        pipeline.submit(frame, timestamp=float(i))

    # Collect results
    results = []
    while len(results) < num_frames:
        result = pipeline.get_result(timeout=1.0)
        if result:
            results.append(result)

    total_time = time.time() - start_time
    pipeline.stop()

    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Throughput: {num_frames/total_time:.2f} fps")

    stats = pipeline.get_stats()
    logger.info(f"Frames processed: {stats['frames_processed']}")
    logger.info(f"Frames dropped: {stats['frames_dropped']}")
    logger.info(f"Avg latency: {stats['avg_latency']*1000:.2f} ms")

    return stats


def test_video_inference(engine: OptimizedInferenceEngine, video_path: str):
    """Test video inference performance"""
    logger.info("=" * 60)
    logger.info(f"Testing Video Inference: {video_path}")
    logger.info("=" * 60)

    batch_processor = BatchProcessor(batch_size=8, max_workers=4)

    start_time = time.time()

    results = batch_processor.process_video(
        video_path=video_path,
        inference_fn=lambda f, t: engine.infer(f, t),
        frame_skip=1
    )

    total_time = time.time() - start_time

    logger.info(f"Total frames: {len(results)}")
    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Throughput: {len(results)/total_time:.2f} fps")
    logger.info(f"Avg per frame: {total_time/len(results)*1000:.2f} ms")

    # Check if meets requirements
    avg_time_per_frame = total_time / len(results) if results else 0
    meets_requirement = avg_time_per_frame < 0.5  # < 500ms per frame for 15s video

    logger.info(f"Meets 5-15s requirement: {'YES' if meets_requirement else 'NO'}")

    return {
        'total_frames': len(results),
        'total_time': total_time,
        'throughput': len(results) / total_time if total_time > 0 else 0,
        'meets_requirement': meets_requirement
    }


def run_full_benchmark(
    model_path: str,
    device: str = "cuda",
    use_onnx: bool = True,
    quantization: str = "int8",
    video_path: str = None
):
    """Run full performance benchmark"""
    logger.info("=" * 60)
    logger.info("Starting Full Performance Benchmark")
    logger.info("=" * 60)
    logger.info(f"Model: {model_path}")
    logger.info(f"Device: {device}")
    logger.info(f"ONNX: {use_onnx}")
    logger.info(f"Quantization: {quantization}")
    logger.info("=" * 60)

    # Initialize engine
    engine = OptimizedInferenceEngine(
        model_path=model_path,
        device=device,
        use_onnx=use_onnx,
        quantization=quantization,
        cache_enabled=True
    )

    results = {}

    # Test 1: Single frame inference
    results['single_frame'] = test_single_frame_inference(engine, num_frames=100)

    # Test 2: Batch inference
    results['batch'] = test_batch_inference(engine, num_frames=100, batch_size=8)

    # Test 3: Async pipeline
    results['async_pipeline'] = test_async_pipeline(engine, num_frames=100)

    # Test 4: Video inference (if video provided)
    if video_path and Path(video_path).exists():
        results['video'] = test_video_inference(engine, video_path)

    # Print summary
    logger.info("=" * 60)
    logger.info("Benchmark Summary")
    logger.info("=" * 60)
    logger.info(f"Single Frame Throughput: {results['single_frame']['throughput']:.2f} fps")
    logger.info(f"Batch Throughput: {results['batch']['throughput']:.2f} fps")
    logger.info(f"Async Pipeline Throughput: {results['async_pipeline']['throughput']:.2f} fps")

    if 'video' in results:
        logger.info(f"Video Processing: {results['video']['throughput']:.2f} fps")
        logger.info(f"Meets 5-15s requirement: {results['video']['meets_requirement']}")

    # Identify bottlenecks
    logger.info("=" * 60)
    logger.info("Bottleneck Analysis")
    logger.info("=" * 60)

    monitor = PerformanceMonitor()
    for stat in results['single_frame']['inference_times'] if 'inference_times' in results['single_frame'] else []:
        monitor.record_inference(stat)

    bottlenecks = monitor.identify_bottlenecks()
    if bottlenecks:
        for bottleneck in bottlenecks:
            logger.info(f"- {bottleneck}")
    else:
        logger.info("No significant bottlenecks detected")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performance testing for inference engine")
    parser.add_argument("--model", type=str, required=True, help="Path to model weights")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--onnx", action="store_true", help="Use ONNX Runtime")
    parser.add_argument("--quantization", type=str, default="int8", help="Quantization (int8/fp16/none)")
    parser.add_argument("--video", type=str, help="Path to test video")

    args = parser.parse_args()

    run_full_benchmark(
        model_path=args.model,
        device=args.device,
        use_onnx=args.onnx,
        quantization=args.quantization if args.quantization != "none" else None,
        video_path=args.video
    )
