#!/usr/bin/env python3
"""
INT8量化脚本
为TensorRT提供INT8量化校准
"""

import os
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from pathlib import Path
import logging
from typing import List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageCalibrator(trt.IInt8EntropyCalibrator2):
    """INT8校准器"""

    def __init__(self, calibration_images: List[str], batch_size: int = 1,
                 input_shape: tuple = (640, 640), cache_file: str = "calibration.cache"):
        trt.IInt8EntropyCalibrator2.__init__(self)

        self.calibration_images = calibration_images
        self.batch_size = batch_size
        self.input_shape = input_shape
        self.cache_file = cache_file
        self.current_index = 0

        # 计算输入大小
        self.input_size = batch_size * 3 * input_shape[0] * input_shape[1] * np.dtype(np.float32).itemsize

        # 分配GPU内存
        self.device_input = cuda.mem_alloc(self.input_size)

        logger.info(f"Calibrator initialized with {len(calibration_images)} images")

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        """获取下一批数据"""
        if self.current_index >= len(self.calibration_images):
            return None

        batch_images = []
        for i in range(self.batch_size):
            if self.current_index >= len(self.calibration_images):
                break

            img_path = self.calibration_images[self.current_index]
            self.current_index += 1

            # 读取和预处理图像
            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"Failed to read image: {img_path}")
                continue

            # 预处理：resize, normalize
            img = cv2.resize(img, self.input_shape)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))  # HWC to CHW
            batch_images.append(img)

        if not batch_images:
            return None

        # 转换为numpy数组
        batch = np.array(batch_images, dtype=np.float32)

        # 复制到GPU
        cuda.memcpy_htod(self.device_input, batch.ravel())

        return [int(self.device_input)]

    def read_calibration_cache(self):
        """读取校准缓存"""
        if os.path.exists(self.cache_file):
            logger.info(f"Reading calibration cache from {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        """写入校准缓存"""
        logger.info(f"Writing calibration cache to {self.cache_file}")
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def prepare_calibration_dataset(dataset_dir: str, num_images: int = 500) -> List[str]:
    """准备校准数据集"""
    logger.info(f"Preparing calibration dataset from {dataset_dir}")

    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []

    for ext in image_extensions:
        image_files.extend(Path(dataset_dir).rglob(f"*{ext}"))

    # 限制数量
    if len(image_files) > num_images:
        import random
        image_files = random.sample(image_files, num_images)

    image_paths = [str(f) for f in image_files]
    logger.info(f"Found {len(image_paths)} calibration images")

    return image_paths


def build_int8_engine(onnx_path: str, engine_path: str, calibration_images: List[str],
                      batch_size: int = 1, workspace_size: int = 2):
    """构建INT8 TensorRT引擎"""
    logger.info("Building INT8 TensorRT engine with calibration")

    TRT_LOGGER = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # 解析ONNX
    logger.info(f"Parsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            logger.error("Failed to parse ONNX model")
            for error in range(parser.num_errors):
                logger.error(parser.get_error(error))
            return None

    # 配置builder
    config = builder.create_builder_config()
    config.max_workspace_size = workspace_size * (1 << 30)

    # 启用INT8
    if builder.platform_has_fast_int8:
        logger.info("Enabling INT8 mode")
        config.set_flag(trt.BuilderFlag.INT8)

        # 创建校准器
        calibrator = ImageCalibrator(
            calibration_images=calibration_images,
            batch_size=batch_size,
            cache_file=engine_path.replace('.engine', '.cache')
        )
        config.int8_calibrator = calibrator
    else:
        logger.error("INT8 not supported on this platform")
        return None

    # 构建引擎
    logger.info("Building engine with INT8 calibration... This may take a while")
    engine = builder.build_engine(network, config)

    if engine is None:
        logger.error("Failed to build engine")
        return None

    # 保存引擎
    logger.info(f"Saving INT8 engine to {engine_path}")
    with open(engine_path, 'wb') as f:
        f.write(engine.serialize())

    logger.info("INT8 engine built successfully!")
    return engine


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build INT8 quantized TensorRT engine")
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--output", type=str, required=True, help="Output engine path")
    parser.add_argument("--calibration-dir", type=str, required=True,
                       help="Directory containing calibration images")
    parser.add_argument("--num-images", type=int, default=500,
                       help="Number of calibration images")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--workspace", type=int, default=2, help="Workspace size in GB")

    args = parser.parse_args()

    # 准备校准数据集
    calibration_images = prepare_calibration_dataset(args.calibration_dir, args.num_images)

    if not calibration_images:
        logger.error("No calibration images found")
        return

    # 构建INT8引擎
    engine = build_int8_engine(
        onnx_path=args.onnx,
        engine_path=args.output,
        calibration_images=calibration_images,
        batch_size=args.batch_size,
        workspace_size=args.workspace
    )

    if engine:
        logger.info("INT8 quantization completed successfully!")
    else:
        logger.error("INT8 quantization failed")


if __name__ == "__main__":
    main()
