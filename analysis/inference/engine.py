"""
Optimized Inference Engine
Core engine with model optimization and caching
"""

import time
import logging
from typing import Dict, List, Optional, Union
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort

from .quantization import ModelQuantizer
from .onnx_exporter import ONNXExporter
from .cache import InferenceCache
from .performance_monitor import PerformanceMonitor

logger = logging.getLogger(__name__)


class OptimizedInferenceEngine:
    """
    Optimized inference engine with multiple acceleration strategies
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        use_onnx: bool = True,
        use_tensorrt: bool = False,
        quantization: Optional[str] = "int8",  # None, "int8", "fp16"
        cache_enabled: bool = True,
        batch_size: int = 8
    ):
        """
        Initialize optimized inference engine

        Args:
            model_path: Path to model weights
            device: Device to run inference on
            use_onnx: Use ONNX Runtime for inference
            use_tensorrt: Use TensorRT for inference (requires GPU)
            quantization: Quantization mode
            cache_enabled: Enable feature caching
            batch_size: Batch size for inference
        """
        self.model_path = Path(model_path)
        self.device = device
        self.use_onnx = use_onnx
        self.use_tensorrt = use_tensorrt
        self.quantization = quantization
        self.batch_size = batch_size

        # Initialize components
        self.cache = InferenceCache() if cache_enabled else None
        self.monitor = PerformanceMonitor()

        # Load and optimize model
        self.model = None
        self.onnx_session = None
        self._initialize_model()

        logger.info(f"Initialized OptimizedInferenceEngine: device={device}, "
                   f"onnx={use_onnx}, quantization={quantization}")

    def _initialize_model(self):
        """Initialize and optimize model"""
        if self.use_onnx:
            self._initialize_onnx()
        else:
            self._initialize_pytorch()

    def _initialize_pytorch(self):
        """Initialize PyTorch model with optimizations"""
        from ultralytics import YOLO

        # Load model
        self.model = YOLO(str(self.model_path))
        self.model.to(self.device)

        # Apply quantization
        if self.quantization == "int8":
            quantizer = ModelQuantizer(self.model.model, quantization_type="int8")
            self.model.model = quantizer.quantize()
            logger.info("Applied INT8 quantization")
        elif self.quantization == "fp16" and self.device == "cuda":
            self.model.model = self.model.model.half()
            logger.info("Applied FP16 quantization")

        # Set to eval mode
        self.model.model.eval()

    def _initialize_onnx(self):
        """Initialize ONNX Runtime session"""
        onnx_path = self.model_path.with_suffix('.onnx')

        # Export to ONNX if not exists
        if not onnx_path.exists():
            logger.info(f"Exporting model to ONNX: {onnx_path}")
            exporter = ONNXExporter(str(self.model_path))
            onnx_path = exporter.export(
                output_path=str(onnx_path),
                quantization=self.quantization
            )

        # Create ONNX Runtime session
        providers = self._get_onnx_providers()
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4

        self.onnx_session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=providers
        )

        logger.info(f"Loaded ONNX model with providers: {providers}")

    def _get_onnx_providers(self) -> List[str]:
        """Get ONNX Runtime execution providers"""
        providers = []

        if self.use_tensorrt and self.device == "cuda":
            providers.append('TensorrtExecutionProvider')

        if self.device == "cuda":
            providers.append('CUDAExecutionProvider')

        providers.append('CPUExecutionProvider')

        return providers

    def infer(
        self,
        frame: np.ndarray,
        timestamp: float,
        use_cache: bool = True
    ) -> Dict:
        """
        Run inference on single frame

        Args:
            frame: Input frame (BGR format)
            timestamp: Frame timestamp
            use_cache: Use cached results if available

        Returns:
            Inference results
        """
        start_time = time.time()

        # Check cache
        if use_cache and self.cache:
            cache_key = self.cache.generate_key(frame)
            cached_result = self.cache.get(cache_key)
            if cached_result is not None:
                self.monitor.record_inference(
                    inference_time=time.time() - start_time,
                    from_cache=True
                )
                return cached_result

        # Run inference
        if self.use_onnx:
            results = self._infer_onnx(frame)
        else:
            results = self._infer_pytorch(frame)

        # Add metadata
        results['timestamp'] = timestamp
        results['inference_time'] = time.time() - start_time

        # Cache results
        if use_cache and self.cache:
            self.cache.put(cache_key, results)

        # Record metrics
        self.monitor.record_inference(
            inference_time=results['inference_time'],
            from_cache=False
        )

        return results

    def _infer_pytorch(self, frame: np.ndarray) -> Dict:
        """Run PyTorch inference"""
        with torch.no_grad():
            results = self.model(frame, verbose=False)[0]

        # Parse results
        detections = []
        if results.boxes is not None:
            boxes = results.boxes.cpu().numpy()
            for box in boxes:
                detections.append({
                    'bbox': box.xyxy[0].tolist(),
                    'confidence': float(box.conf[0]),
                    'class_id': int(box.cls[0])
                })

        return {'detections': detections}

    def _infer_onnx(self, frame: np.ndarray) -> Dict:
        """Run ONNX Runtime inference"""
        # Preprocess
        input_tensor = self._preprocess_frame(frame)

        # Run inference
        input_name = self.onnx_session.get_inputs()[0].name
        outputs = self.onnx_session.run(None, {input_name: input_tensor})

        # Postprocess
        detections = self._postprocess_onnx_output(outputs)

        return {'detections': detections}

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for ONNX inference"""
        import cv2

        # Resize to model input size
        input_size = (640, 640)
        frame_resized = cv2.resize(frame, input_size)

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        # Normalize
        frame_normalized = frame_rgb.astype(np.float32) / 255.0

        # Transpose to CHW format
        frame_transposed = np.transpose(frame_normalized, (2, 0, 1))

        # Add batch dimension
        input_tensor = np.expand_dims(frame_transposed, axis=0)

        return input_tensor

    def _postprocess_onnx_output(self, outputs: List[np.ndarray]) -> List[Dict]:
        """Postprocess ONNX output"""
        detections = []

        # Parse output (format depends on model)
        # This is a simplified version
        output = outputs[0]

        for detection in output[0]:
            if len(detection) >= 6:
                x1, y1, x2, y2, conf, cls = detection[:6]
                if conf > 0.5:
                    detections.append({
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': float(conf),
                        'class_id': int(cls)
                    })

        return detections

    def infer_batch(
        self,
        frames: List[np.ndarray],
        timestamps: List[float]
    ) -> List[Dict]:
        """
        Run batch inference

        Args:
            frames: List of input frames
            timestamps: List of timestamps

        Returns:
            List of inference results
        """
        results = []

        # Process in batches
        for i in range(0, len(frames), self.batch_size):
            batch_frames = frames[i:i + self.batch_size]
            batch_timestamps = timestamps[i:i + self.batch_size]

            # Run inference on batch
            for frame, timestamp in zip(batch_frames, batch_timestamps):
                result = self.infer(frame, timestamp)
                results.append(result)

        return results

    def get_stats(self) -> Dict:
        """Get performance statistics"""
        return self.monitor.get_stats()

    def clear_cache(self):
        """Clear inference cache"""
        if self.cache:
            self.cache.clear()
