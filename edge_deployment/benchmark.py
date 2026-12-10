#!/usr/bin/env python3
"""
性能基准测试脚本
测试TensorRT引擎在Jetson设备上的性能
"""

import os
import time
import argparse
import logging
import numpy as np
import cv2
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from pathlib import Path
from typing import Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TensorRTInference:
    """TensorRT推理引擎"""

    def __init__(self, engine_path: str):
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = None
        self.context = None
        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = cuda.Stream()

        self._load_engine()

    def _load_engine(self):
        """加载TensorRT引擎"""
        logger.info(f"Loading engine from {self.engine_path}")
        with open(self.engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError("Failed to load engine")

        self.context = self.engine.create_execution_context()

        # 分配内存
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding))
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self.bindings.append(int(device_mem))

            if self.engine.binding_is_input(binding):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})

        logger.info("Engine loaded successfully")

    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """执行推理"""
        # 复制输入数据到GPU
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)

        # 执行推理
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)

        # 复制输出数据到CPU
        cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)
        self.stream.synchronize()

        return self.outputs[0]['host']


def preprocess_image(image_path: str, input_shape: tuple = (640, 640)) -> np.ndarray:
    """预处理图像"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")

    img = cv2.resize(img, input_shape)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC to CHW
    img = np.expand_dims(img, axis=0)  # Add batch dimension

    return img


def benchmark_inference(engine_path: str, test_images: List[str],
                       warmup_runs: int = 10, benchmark_runs: int = 100) -> Dict:
    """性能基准测试"""
    logger.info("Starting benchmark...")

    # 初始化推理引擎
    inference = TensorRTInference(engine_path)

    # 预处理测试图像
    logger.info("Preprocessing test images...")
    preprocessed_images = []
    for img_path in test_images[:10]:  # 最多使用10张图像
        try:
            img = preprocess_image(img_path)
            preprocessed_images.append(img)
        except Exception as e:
            logger.warning(f"Failed to preprocess {img_path}: {e}")

    if not preprocessed_images:
        raise ValueError("No valid test images")

    # 预热
    logger.info(f"Warming up with {warmup_runs} runs...")
    for i in range(warmup_runs):
        img = preprocessed_images[i % len(preprocessed_images)]
        inference.infer(img)

    # 基准测试
    logger.info(f"Running benchmark with {benchmark_runs} runs...")
    latencies = []

    for i in range(benchmark_runs):
        img = preprocessed_images[i % len(preprocessed_images)]

        start_time = time.perf_counter()
        inference.infer(img)
        end_time = time.perf_counter()

        latency = (end_time - start_time) * 1000  # Convert to ms
        latencies.append(latency)

    # 计算统计信息
    latencies = np.array(latencies)
    results = {
        'mean_latency_ms': float(np.mean(latencies)),
        'median_latency_ms': float(np.median(latencies)),
        'std_latency_ms': float(np.std(latencies)),
        'min_latency_ms': float(np.min(latencies)),
        'max_latency_ms': float(np.max(latencies)),
        'p95_latency_ms': float(np.percentile(latencies, 95)),
        'p99_latency_ms': float(np.percentile(latencies, 99)),
        'fps': 1000.0 / float(np.mean(latencies)),
        'total_runs': benchmark_runs
    }

    return results


def get_system_info() -> Dict:
    """获取系统信息"""
    info = {}

    try:
        # Jetson信息
        if os.path.exists('/etc/nv_tegra_release'):
            with open('/etc/nv_tegra_release', 'r') as f:
                info['jetson_version'] = f.read().strip()

        # CUDA版本
        info['cuda_version'] = cuda.Device(0).compute_capability()

        # GPU信息
        device = cuda.Device(0)
        info['gpu_name'] = device.name()
        info['gpu_memory_mb'] = device.total_memory() // (1024 * 1024)

        # CPU信息
        if os.path.exists('/proc/cpuinfo'):
            with open('/proc/cpuinfo', 'r') as f:
                cpuinfo = f.read()
                info['cpu_model'] = [line.split(':')[1].strip()
                                    for line in cpuinfo.split('\n')
                                    if 'model name' in line][0]

        # 内存信息
        if os.path.exists('/proc/meminfo'):
            with open('/proc/meminfo', 'r') as f:
                meminfo = f.read()
                total_mem = [line.split(':')[1].strip()
                           for line in meminfo.split('\n')
                           if 'MemTotal' in line][0]
                info['total_memory'] = total_mem

    except Exception as e:
        logger.warning(f"Failed to get system info: {e}")

    return info


def print_results(results: Dict, system_info: Dict):
    """打印结果"""
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)

    print("\nSystem Information:")
    for key, value in system_info.items():
        print(f"  {key}: {value}")

    print("\nPerformance Metrics:")
    print(f"  Mean Latency:   {results['mean_latency_ms']:.2f} ms")
    print(f"  Median Latency: {results['median_latency_ms']:.2f} ms")
    print(f"  Std Deviation:  {results['std_latency_ms']:.2f} ms")
    print(f"  Min Latency:    {results['min_latency_ms']:.2f} ms")
    print(f"  Max Latency:    {results['max_latency_ms']:.2f} ms")
    print(f"  P95 Latency:    {results['p95_latency_ms']:.2f} ms")
    print(f"  P99 Latency:    {results['p99_latency_ms']:.2f} ms")
    print(f"  Throughput:     {results['fps']:.2f} FPS")
    print(f"  Total Runs:     {results['total_runs']}")

    print("\n" + "="*60)


def main():
    parser = argparse.ArgumentParser(description="Benchmark TensorRT engine")
    parser.add_argument("--engine", type=str, required=True, help="Path to TensorRT engine")
    parser.add_argument("--images", type=str, required=True, help="Directory containing test images")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup runs")
    parser.add_argument("--runs", type=int, default=100, help="Number of benchmark runs")
    parser.add_argument("--output", type=str, help="Output JSON file for results")

    args = parser.parse_args()

    # 查找测试图像
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    test_images = []
    for ext in image_extensions:
        test_images.extend(Path(args.images).rglob(f"*{ext}"))

    test_images = [str(f) for f in test_images]

    if not test_images:
        logger.error(f"No test images found in {args.images}")
        return

    logger.info(f"Found {len(test_images)} test images")

    # 获取系统信息
    system_info = get_system_info()

    # 运行基准测试
    results = benchmark_inference(
        engine_path=args.engine,
        test_images=test_images,
        warmup_runs=args.warmup,
        benchmark_runs=args.runs
    )

    # 打印结果
    print_results(results, system_info)

    # 保存结果
    if args.output:
        import json
        output_data = {
            'system_info': system_info,
            'results': results
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
