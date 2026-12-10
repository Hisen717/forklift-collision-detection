"""
Example Usage Script
Demonstrates how to use the optimized inference engine
"""

import logging
from pathlib import Path
import cv2

from engine import OptimizedInferenceEngine
from batch_processor import BatchProcessor
from async_pipeline import AsyncInferencePipeline
from api import run_api

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_single_frame():
    """Example: Single frame inference"""
    logger.info("Example: Single Frame Inference")

    # Initialize engine
    engine = OptimizedInferenceEngine(
        model_path="path/to/model.pt",
        device="cuda",
        use_onnx=True,
        quantization="int8",
        cache_enabled=True
    )

    # Load frame
    frame = cv2.imread("path/to/image.jpg")

    # Run inference
    result = engine.infer(frame, timestamp=0.0)

    logger.info(f"Detections: {len(result['detections'])}")
    logger.info(f"Inference time: {result['inference_time']*1000:.2f} ms")


def example_video_processing():
    """Example: Video processing with batch inference"""
    logger.info("Example: Video Processing")

    # Initialize engine
    engine = OptimizedInferenceEngine(
        model_path="path/to/model.pt",
        device="cuda",
        use_onnx=True,
        quantization="int8"
    )

    # Initialize batch processor
    batch_processor = BatchProcessor(batch_size=8, max_workers=4)

    # Process video
    results = batch_processor.process_video(
        video_path="path/to/video.mp4",
        inference_fn=lambda f, t: engine.infer(f, t),
        frame_skip=1
    )

    logger.info(f"Processed {len(results)} frames")

    # Get statistics
    stats = engine.get_stats()
    logger.info(f"Avg inference time: {stats['avg_inference_time']*1000:.2f} ms")
    logger.info(f"Throughput: {stats['throughput']:.2f} fps")


def example_async_pipeline():
    """Example: Async pipeline for real-time processing"""
    logger.info("Example: Async Pipeline")

    # Initialize engine
    engine = OptimizedInferenceEngine(
        model_path="path/to/model.pt",
        device="cuda",
        use_onnx=True,
        quantization="int8"
    )

    # Initialize async pipeline
    pipeline = AsyncInferencePipeline(
        inference_engine=engine,
        max_queue_size=32,
        num_workers=2
    )
    pipeline.start()

    # Open video
    cap = cv2.VideoCapture("path/to/video.mp4")

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Submit frame
        pipeline.submit(frame, timestamp=float(frame_idx))

        # Get result (non-blocking)
        result = pipeline.get_result(timeout=0.01)
        if result:
            logger.info(f"Frame {frame_idx}: {len(result['detections'])} detections")

        frame_idx += 1

    cap.release()
    pipeline.stop()

    # Get statistics
    stats = pipeline.get_stats()
    logger.info(f"Frames processed: {stats['frames_processed']}")
    logger.info(f"Avg latency: {stats['avg_latency']*1000:.2f} ms")


def example_api_server():
    """Example: Run FastAPI server"""
    logger.info("Example: FastAPI Server")

    # Run API server
    run_api(
        model_path="path/to/model.pt",
        host="0.0.0.0",
        port=8000,
        device="cuda",
        use_onnx=True,
        quantization="int8"
    )


if __name__ == "__main__":
    # Run examples
    # example_single_frame()
    # example_video_processing()
    # example_async_pipeline()
    # example_api_server()

    logger.info("See function implementations for usage examples")
