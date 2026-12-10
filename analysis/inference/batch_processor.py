"""
Batch Processor
Efficient batch processing for video inference
"""

import logging
from typing import List, Dict, Optional
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
import threading

logger = logging.getLogger(__name__)


class BatchProcessor:
    """
    Batch processor for efficient video inference
    """

    def __init__(
        self,
        batch_size: int = 8,
        max_workers: int = 4,
        prefetch_size: int = 16
    ):
        """
        Initialize batch processor

        Args:
            batch_size: Batch size for inference
            max_workers: Number of worker threads
            prefetch_size: Number of frames to prefetch
        """
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.prefetch_size = prefetch_size

        self.frame_queue = queue.Queue(maxsize=prefetch_size)
        self.result_queue = queue.Queue()

    def process_video(
        self,
        video_path: str,
        inference_fn,
        frame_skip: int = 1
    ) -> List[Dict]:
        """
        Process video with batch inference

        Args:
            video_path: Path to video file
            inference_fn: Inference function
            frame_skip: Process every Nth frame

        Returns:
            List of inference results
        """
        import cv2

        results = []
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return results

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Processing video: {video_path}, frames={frame_count}, fps={fps}")

        # Collect frames in batches
        batch_frames = []
        batch_timestamps = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Skip frames
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            timestamp = frame_idx / fps
            batch_frames.append(frame)
            batch_timestamps.append(timestamp)

            # Process batch when full
            if len(batch_frames) >= self.batch_size:
                batch_results = self._process_batch(
                    batch_frames,
                    batch_timestamps,
                    inference_fn
                )
                results.extend(batch_results)

                batch_frames = []
                batch_timestamps = []

            frame_idx += 1

        # Process remaining frames
        if batch_frames:
            batch_results = self._process_batch(
                batch_frames,
                batch_timestamps,
                inference_fn
            )
            results.extend(batch_results)

        cap.release()
        logger.info(f"Processed {len(results)} frames from video")

        return results

    def _process_batch(
        self,
        frames: List[np.ndarray],
        timestamps: List[float],
        inference_fn
    ) -> List[Dict]:
        """Process a batch of frames"""
        results = []

        # Use thread pool for parallel processing
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []

            for frame, timestamp in zip(frames, timestamps):
                future = executor.submit(inference_fn, frame, timestamp)
                futures.append((future, timestamp))

            # Collect results
            for future, timestamp in futures:
                try:
                    result = future.result(timeout=30)
                    results.append(result)
                except Exception as e:
                    logger.error(f"Batch processing failed for timestamp {timestamp}: {e}")

        return results

    def process_batch_parallel(
        self,
        frames: List[np.ndarray],
        timestamps: List[float],
        inference_fn
    ) -> List[Dict]:
        """
        Process batch with parallel execution

        Args:
            frames: List of frames
            timestamps: List of timestamps
            inference_fn: Inference function

        Returns:
            List of results
        """
        return self._process_batch(frames, timestamps, inference_fn)
