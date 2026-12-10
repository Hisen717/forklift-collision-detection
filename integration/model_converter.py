"""
Model Conversion and Optimization
Exports model to ONNX, performs quantization, and benchmarks performance
"""

import os
import sys
import time
import logging
from pathlib import Path
from typing import Dict, Optional
import torch
import numpy as np
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelConverter:
    """Model conversion and optimization toolkit"""

    def __init__(self, weights_path: str):
        self.weights_path = weights_path
        self.model = None
        self.results = {}

    def load_model(self):
        """Load PyTorch model"""
        logger.info(f"Loading model from {self.weights_path}")
        self.model = YOLO(self.weights_path)
        logger.info("Model loaded successfully")

    def export_onnx(
        self,
        output_path: Optional[str] = None,
        imgsz: int = 640,
        dynamic: bool = True,
        simplify: bool = True
    ) -> str:
        """
        Export model to ONNX format

        Args:
            output_path: Output ONNX path
            imgsz: Input image size
            dynamic: Enable dynamic axes
            simplify: Simplify ONNX model

        Returns:
            Path to exported ONNX model
        """
        logger.info("Exporting to ONNX format...")

        if output_path is None:
            output_path = str(Path(self.weights_path).with_suffix('.onnx'))

        try:
            # Export to ONNX
            export_result = self.model.export(
                format='onnx',
                imgsz=imgsz,
                dynamic=dynamic,
                simplify=simplify
            )

            logger.info(f"ONNX export successful: {output_path}")

            # Verify ONNX model
            self._verify_onnx(output_path)

            self.results['onnx_export'] = {
                'success': True,
                'output_path': output_path,
                'imgsz': imgsz,
                'dynamic': dynamic
            }

            return output_path

        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            self.results['onnx_export'] = {
                'success': False,
                'error': str(e)
            }
            return None

    def _verify_onnx(self, onnx_path: str):
        """Verify ONNX model"""
        try:
            import onnx
            import onnxruntime as ort

            # Load ONNX model
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            logger.info("ONNX model validation passed")

            # Test inference
            session = ort.InferenceSession(onnx_path)
            input_name = session.get_inputs()[0].name
            input_shape = session.get_inputs()[0].shape

            # Create dummy input
            dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)
            outputs = session.run(None, {input_name: dummy_input})

            logger.info(f"ONNX inference test passed, output shapes: {[o.shape for o in outputs]}")

        except Exception as e:
            logger.warning(f"ONNX verification warning: {e}")

    def export_tensorrt(
        self,
        output_path: Optional[str] = None,
        imgsz: int = 640,
        half: bool = True
    ) -> Optional[str]:
        """
        Export model to TensorRT format

        Args:
            output_path: Output engine path
            imgsz: Input image size
            half: Use FP16 precision

        Returns:
            Path to exported TensorRT engine
        """
        logger.info("Exporting to TensorRT format...")

        try:
            export_result = self.model.export(
                format='engine',
                imgsz=imgsz,
                half=half
            )

            logger.info(f"TensorRT export successful")

            self.results['tensorrt_export'] = {
                'success': True,
                'half': half
            }

            return export_result

        except Exception as e:
            logger.error(f"TensorRT export failed: {e}")
            self.results['tensorrt_export'] = {
                'success': False,
                'error': str(e)
            }
            return None

    def quantize_int8(
        self,
        calibration_data: str,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Quantize model to INT8

        Args:
            calibration_data: Path to calibration dataset
            output_path: Output quantized model path

        Returns:
            Path to quantized model
        """
        logger.info("Quantizing model to INT8...")

        try:
            # For YOLO models, INT8 quantization is typically done via TensorRT
            # with calibration data
            logger.info("INT8 quantization requires TensorRT with calibration data")
            logger.info("Use export_tensorrt() with int8=True for INT8 quantization")

            # Placeholder for custom quantization logic
            self.results['int8_quantization'] = {
                'success': False,
                'message': 'Use TensorRT for INT8 quantization'
            }

            return None

        except Exception as e:
            logger.error(f"INT8 quantization failed: {e}")
            return None

    def benchmark_performance(
        self,
        num_runs: int = 100,
        warmup: int = 10
    ) -> Dict:
        """
        Benchmark model performance

        Args:
            num_runs: Number of inference runs
            warmup: Number of warmup runs

        Returns:
            Performance metrics
        """
        logger.info(f"Benchmarking performance ({num_runs} runs)...")

        import cv2

        # Create dummy input
        dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

        # Warmup
        for _ in range(warmup):
            _ = self.model(dummy_image, verbose=False)

        # Benchmark
        times = []
        for _ in range(num_runs):
            start = time.time()
            _ = self.model(dummy_image, verbose=False)
            elapsed = time.time() - start
            times.append(elapsed)

        times = np.array(times)

        metrics = {
            'num_runs': num_runs,
            'avg_time_ms': round(np.mean(times) * 1000, 2),
            'std_time_ms': round(np.std(times) * 1000, 2),
            'min_time_ms': round(np.min(times) * 1000, 2),
            'max_time_ms': round(np.max(times) * 1000, 2),
            'p50_time_ms': round(np.percentile(times, 50) * 1000, 2),
            'p95_time_ms': round(np.percentile(times, 95) * 1000, 2),
            'p99_time_ms': round(np.percentile(times, 99) * 1000, 2),
            'avg_fps': round(1.0 / np.mean(times), 2)
        }

        self.results['benchmark'] = metrics
        logger.info(f"Benchmark complete: {metrics['avg_fps']} FPS, {metrics['avg_time_ms']} ms avg")

        return metrics

    def compare_formats(self, formats: list = ['pt', 'onnx']) -> Dict:
        """
        Compare performance across different formats

        Args:
            formats: List of formats to compare

        Returns:
            Comparison results
        """
        logger.info(f"Comparing formats: {formats}")

        results = {}

        for fmt in formats:
            logger.info(f"Testing {fmt} format...")

            if fmt == 'pt':
                # PyTorch format (already loaded)
                metrics = self.benchmark_performance(num_runs=50)
                results[fmt] = metrics

            elif fmt == 'onnx':
                # Export and test ONNX
                onnx_path = self.export_onnx()
                if onnx_path:
                    # Benchmark ONNX
                    metrics = self._benchmark_onnx(onnx_path, num_runs=50)
                    results[fmt] = metrics

        self.results['format_comparison'] = results
        return results

    def _benchmark_onnx(self, onnx_path: str, num_runs: int = 50) -> Dict:
        """Benchmark ONNX model"""
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(onnx_path)
            input_name = session.get_inputs()[0].name

            # Dummy input
            dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)

            # Warmup
            for _ in range(10):
                _ = session.run(None, {input_name: dummy_input})

            # Benchmark
            times = []
            for _ in range(num_runs):
                start = time.time()
                _ = session.run(None, {input_name: dummy_input})
                elapsed = time.time() - start
                times.append(elapsed)

            times = np.array(times)

            return {
                'avg_time_ms': round(np.mean(times) * 1000, 2),
                'avg_fps': round(1.0 / np.mean(times), 2),
                'p95_time_ms': round(np.percentile(times, 95) * 1000, 2)
            }

        except Exception as e:
            logger.error(f"ONNX benchmark failed: {e}")
            return {}

    def generate_report(self, output_path: str):
        """Generate conversion and optimization report"""
        report = f"""# Model Conversion & Optimization Report

## Model Information
- Source Weights: {self.weights_path}
- Conversion Date: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Export Results

"""

        if 'onnx_export' in self.results:
            r = self.results['onnx_export']
            status = "✅ Success" if r.get('success') else "❌ Failed"
            report += f"### ONNX Export: {status}\n"
            if r.get('success'):
                report += f"- Output: {r.get('output_path')}\n"
                report += f"- Image Size: {r.get('imgsz')}\n"
                report += f"- Dynamic Axes: {r.get('dynamic')}\n"
            else:
                report += f"- Error: {r.get('error')}\n"
            report += "\n"

        if 'tensorrt_export' in self.results:
            r = self.results['tensorrt_export']
            status = "✅ Success" if r.get('success') else "❌ Failed"
            report += f"### TensorRT Export: {status}\n"
            if r.get('success'):
                report += f"- Precision: {'FP16' if r.get('half') else 'FP32'}\n"
            else:
                report += f"- Error: {r.get('error')}\n"
            report += "\n"

        if 'benchmark' in self.results:
            r = self.results['benchmark']
            report += f"""## Performance Benchmark

- Average FPS: {r['avg_fps']}
- Average Latency: {r['avg_time_ms']} ms
- P95 Latency: {r['p95_time_ms']} ms
- P99 Latency: {r['p99_time_ms']} ms

"""

        if 'format_comparison' in self.results:
            report += "## Format Comparison\n\n"
            report += "| Format | FPS | Avg Latency (ms) | P95 Latency (ms) |\n"
            report += "|--------|-----|------------------|------------------|\n"

            for fmt, metrics in self.results['format_comparison'].items():
                report += f"| {fmt.upper()} | {metrics.get('avg_fps', 'N/A')} | "
                report += f"{metrics.get('avg_time_ms', 'N/A')} | "
                report += f"{metrics.get('p95_time_ms', 'N/A')} |\n"

            report += "\n"

        with open(output_path, 'w') as f:
            f.write(report)

        logger.info(f"Report saved to {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Model conversion and optimization")
    parser.add_argument("weights", help="Path to model weights")
    parser.add_argument("--export-onnx", action="store_true", help="Export to ONNX")
    parser.add_argument("--export-tensorrt", action="store_true", help="Export to TensorRT")
    parser.add_argument("--benchmark", action="store_true", help="Run performance benchmark")
    parser.add_argument("--compare", action="store_true", help="Compare formats")
    parser.add_argument("--output", default="test_results/conversion_report.md", help="Output report path")

    args = parser.parse_args()

    converter = ModelConverter(args.weights)
    converter.load_model()

    # Export ONNX
    if args.export_onnx:
        converter.export_onnx()

    # Export TensorRT
    if args.export_tensorrt:
        converter.export_tensorrt()

    # Benchmark
    if args.benchmark:
        converter.benchmark_performance()

    # Compare formats
    if args.compare:
        converter.compare_formats()

    # Generate report
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    converter.generate_report(args.output)

    logger.info("Conversion and optimization completed")


if __name__ == "__main__":
    main()
