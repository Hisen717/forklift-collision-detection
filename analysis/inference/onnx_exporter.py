"""
ONNX Model Exporter
Export PyTorch models to ONNX format with optimizations
"""

import logging
from pathlib import Path
from typing import Optional, Tuple
import torch
import onnx
import onnxruntime as ort

logger = logging.getLogger(__name__)


class ONNXExporter:
    """
    Export PyTorch models to ONNX format
    """

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (640, 640)
    ):
        """
        Initialize ONNX exporter

        Args:
            model_path: Path to PyTorch model
            input_size: Model input size (height, width)
        """
        self.model_path = Path(model_path)
        self.input_size = input_size

    def export(
        self,
        output_path: str,
        quantization: Optional[str] = None,
        opset_version: int = 12
    ) -> Path:
        """
        Export model to ONNX

        Args:
            output_path: Output ONNX file path
            quantization: Quantization type ("int8", "fp16", or None)
            opset_version: ONNX opset version

        Returns:
            Path to exported ONNX model
        """
        output_path = Path(output_path)

        try:
            # Load PyTorch model
            from ultralytics import YOLO
            model = YOLO(str(self.model_path))

            # Export to ONNX using ultralytics built-in export
            logger.info(f"Exporting model to ONNX: {output_path}")

            export_args = {
                'format': 'onnx',
                'imgsz': self.input_size,
                'opset': opset_version,
                'simplify': True
            }

            # Add quantization if specified
            if quantization == "fp16":
                export_args['half'] = True
            elif quantization == "int8":
                export_args['int8'] = True

            # Export
            model.export(**export_args)

            # The exported file will be in the same directory as the model
            exported_path = self.model_path.with_suffix('.onnx')

            # Move to desired location if different
            if exported_path != output_path:
                import shutil
                shutil.move(str(exported_path), str(output_path))

            # Optimize ONNX model
            self._optimize_onnx(output_path)

            logger.info(f"Successfully exported ONNX model to {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            raise

    def _optimize_onnx(self, onnx_path: Path):
        """Optimize ONNX model"""
        try:
            # Load ONNX model
            model = onnx.load(str(onnx_path))

            # Check model
            onnx.checker.check_model(model)

            # Optimize
            from onnxruntime.transformers import optimizer
            optimized_model = optimizer.optimize_model(
                str(onnx_path),
                model_type='bert',  # Generic optimization
                num_heads=0,
                hidden_size=0
            )

            # Save optimized model
            if optimized_model:
                optimized_model.save_model_to_file(str(onnx_path))
                logger.info("ONNX model optimized")

        except Exception as e:
            logger.warning(f"ONNX optimization failed (non-critical): {e}")

    def validate(self, onnx_path: Path) -> bool:
        """
        Validate exported ONNX model

        Args:
            onnx_path: Path to ONNX model

        Returns:
            True if valid
        """
        try:
            # Load and check model
            model = onnx.load(str(onnx_path))
            onnx.checker.check_model(model)

            # Test inference
            session = ort.InferenceSession(str(onnx_path))

            # Create dummy input
            import numpy as np
            dummy_input = np.random.randn(1, 3, *self.input_size).astype(np.float32)

            # Run inference
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: dummy_input})

            logger.info("ONNX model validation passed")
            return True

        except Exception as e:
            logger.error(f"ONNX validation failed: {e}")
            return False
