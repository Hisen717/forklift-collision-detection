"""
Async Inference Pipeline
Asynchronous inference pipeline for real-time processing
"""

import asyncio
import logging
from typing import Dict, Optional, Callable
from queue import Queue
import threading
import time
import numpy as np

logger = logging.getLogger(__name__)


class AsyncInferencePipeline:
    """
    Asynchronous inference pipeline
    Decouples frame capture, preprocessing, inference, and postprocessing
    """

    def __init__(
        self,
        inference_engine,
        max_queue_size: int = 32,
        num_workers: int = 2
    ):
        """
        Initialize async pipeline

        Args:
            inference_engine: Inference engine instance
            max_queue_size: Maximum queue size
            num_workers: Number of worker threads
        """
        self.inference_engine = inference_engine
        self.max_queue_size = max_queue_size
        self.num_workers = num_workers

        # Queues
        self.input_queue = Queue(maxsize=max_queue_size)
        self.output_queue = Queue(maxsize=max_queue_size)

        # State
        self.running = False
        self.workers = []

        # Statistics
        self.stats = {
            'frames_processed': 0,
            'frames_dropped': 0,
            'total_latency': 0.0,
            'start_time': None
        }

    def start(self):
        """Start pipeline"""
        if self.running:
            logger.warning("Pipeline already running")
            return

        self.running = True
        self.stats['start_time'] = time.time()

        # Start worker threads
        for i in range(self.num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"InferenceWorker-{i}"
            )
            worker.start()
            self.workers.append(worker)

        logger.info(f"Started async pipeline with {self.num_workers} workers")

    def stop(self):
        """Stop pipeline"""
        self.running = False

        # Wait for workers to finish
        for worker in self.workers:
            worker.join(timeout=5.0)

        self.workers = []
        logger.info("Stopped async pipeline")

    def submit(
        self,
        frame: np.ndarray,
        timestamp: float,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        Submit frame for processing

        Args:
            frame: Input frame
            timestamp: Frame timestamp
            metadata: Optional metadata

        Returns:
            True if submitted successfully
        """
        if not self.running:
            logger.warning("Pipeline not running")
            return False

        # Check if queue is full
        if self.input_queue.full():
            self.stats['frames_dropped'] += 1
            logger.warning("Input queue full, dropping frame")
            return False

        # Add to queue
        task = {
            'frame': frame,
            'timestamp': timestamp,
            'metadata': metadata or {},
            'submit_time': time.time()
        }
        self.input_queue.put(task)

        return True

    def get_result(self, timeout: float = 1.0) -> Optional[Dict]:
        """
        Get processing result

        Args:
            timeout: Timeout in seconds

        Returns:
            Result or None
        """
        try:
            return self.output_queue.get(timeout=timeout)
        except:
            return None

    def _worker_loop(self):
        """Worker thread loop"""
        while self.running:
            try:
                # Get task from queue
                task = self.input_queue.get(timeout=0.1)

                # Run inference
                start_time = time.time()
                result = self.inference_engine.infer(
                    task['frame'],
                    task['timestamp']
                )

                # Calculate latency
                latency = time.time() - task['submit_time']
                inference_time = time.time() - start_time

                # Add metadata
                result['latency'] = latency
                result['inference_time'] = inference_time
                result['metadata'] = task['metadata']

                # Put result in output queue
                if not self.output_queue.full():
                    self.output_queue.put(result)
                else:
                    logger.warning("Output queue full, dropping result")

                # Update stats
                self.stats['frames_processed'] += 1
                self.stats['total_latency'] += latency

            except Exception as e:
                if self.running:
                    logger.error(f"Worker error: {e}")

    def get_stats(self) -> Dict:
        """Get pipeline statistics"""
        elapsed_time = time.time() - self.stats['start_time'] if self.stats['start_time'] else 0

        avg_latency = (
            self.stats['total_latency'] / self.stats['frames_processed']
            if self.stats['frames_processed'] > 0 else 0.0
        )

        throughput = (
            self.stats['frames_processed'] / elapsed_time
            if elapsed_time > 0 else 0.0
        )

        return {
            'frames_processed': self.stats['frames_processed'],
            'frames_dropped': self.stats['frames_dropped'],
            'avg_latency': avg_latency,
            'throughput': throughput,
            'input_queue_size': self.input_queue.qsize(),
            'output_queue_size': self.output_queue.qsize(),
            'elapsed_time': elapsed_time
        }
