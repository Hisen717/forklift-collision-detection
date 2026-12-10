#!/usr/bin/env python3
"""
TensorRT模型转换脚本
将YOLOv8 ONNX模型转换为TensorRT引擎，针对Jetson平台优化
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


class TensorRTConverter:
    """TensorRT转换器"""

    def __init__(self, onnx_path: str, engine_path: str, precision: str = "fp16"):
        self.onnx_path = onnx_path
        self.engine_path = engine_path
        self.precision = precision.lower()

    def build_engine(self, max_batch_size: int = 1, workspace_size: int = 2):
        """构建TensorRT引擎"""
        logger.info(f"Building TensorRT engine from {self.onnx_path}")
        logger.info(f"Precision: {self.precision}, Max batch size: {max_batch_size}")

        # 创建builder和network
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, TRT_LOGGER)

        # 解析ONNX模型
        logger.info("Parsing ONNX model...")
        with open(self.onnx_path, 'rb') as model:
            if not parser.parse(model.read()):
                logger.error("Failed to parse ONNX model")
                for error in range(parser.num_errors):
                    logger.error(parser.get_error(error))
                return None

        # 配置builder
        config = builder.create_builder_config()
        config.max_workspace_size = workspace_size * (1 << 30)  # GB to bytes

        # 设置精度
        if self.precision == "fp16":
            if builder.platform_has_fast_fp16:
                logger.info("Enabling FP16 mode")
                config.set_flag(trt.BuilderFlag.FP16)
            else:
                logger.warning("FP16 not supported, using FP32")
        elif self.precision == "int8":
            if builder.platform_has_fast_int8:
                logger.info("Enabling INT8 mode")
                config.set_flag(trt.BuilderFlag.INT8)
                # INT8需要校准，这里简化处理
                logger.warning("INT8 calibration not implemented, may need manual calibration")
            else:
                logger.warning("INT8 not supported, using FP32")

        # 设置优化配置
        profile = builder.create_optimization_profile()
        input_name = network.get_input(0).name
        input_shape = network.get_input(0).shape

        # 动态batch size支持
        min_shape = (1, input_shape[1], input_shape[2], input_shape[3])
        opt_shape = (max_batch_size, input_shape[1], input_shape[2], input_shape[3])
        max_shape = (max_batch_size, input_shape[1], input_shape[2], input_shape[3])

        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)

        # 构建引擎
        logger.info("Building engine... This may take several minutes")
        engine = builder.build_engine(network, config)

        if engine is None:
            logger.error("Failed to build engine")
            return None

        # 保存引擎
        logger.info(f"Saving engine to {self.engine_path}")
        with open(self.engine_path, 'wb') as f:
            f.write(engine.serialize())

        logger.info("Engine built successfully!")
        return engine

    def verify_engine(self):
        """验证引擎"""
        if not os.path.exists(self.engine_path):
            logger.error(f"Engine file not found: {self.engine_path}")
            return False

        logger.info(f"Verifying engine: {self.engine_path}")
        runtime = trt.Runtime(TRT_LOGGER)

        with open(self.engine_path, 'rb') as f:
            engine = runtime.deserialize_cuda_engine(f.read())

        if engine is None:
            logger.error("Failed to load engine")
            return False

        # 打印引擎信息
        logger.info(f"Engine info:")
        logger.info(f"  - Max batch size: {engine.max_batch_size}")
        logger.info(f"  - Num bindings: {engine.num_bindings}")

        for i in range(engine.num_bindings):
            name = engine.get_binding_name(i)
            shape = engine.get_binding_shape(i)
            dtype = engine.get_binding_dtype(i)
            logger.info(f"  - Binding {i}: {name}, shape={shape}, dtype={dtype}")

        return True


def export_onnx_from_yolov8(model_path: str, output_path: str, imgsz: int = 640):
    """从YOLOv8 PyTorch模型导出ONNX"""
    try:
        from ultralytics import YOLO

        logger.info(f"Loading YOLOv8 model from {model_path}")
        model = YOLO(model_path)

        logger.info(f"Exporting to ONNX: {output_path}")
        model.export(
            format='onnx',
            imgsz=imgsz,
            simplify=True,
            opset=11,
            dynamic=False  # Jetson上建议使用静态shape
        )

        logger.info("ONNX export completed")
        return True
    except Exception as e:
        logger.error(f"Failed to export ONNX: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Convert ONNX model to TensorRT engine")
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--output", type=str, required=True, help="Output TensorRT engine path")
    parser.add_argument("--precision", type=str, default="fp16",
                       choices=["fp32", "fp16", "int8"], help="Precision mode")
    parser.add_argument("--batch-size", type=int, default=1, help="Max batch size")
    parser.add_argument("--workspace", type=int, default=2, help="Workspace size in GB")
    parser.add_argument("--verify", action="store_true", help="Verify engine after build")

    # YOLOv8导出选项
    parser.add_argument("--yolo-model", type=str, help="YOLOv8 model path (.pt)")
    parser.add_argument("--export-onnx", action="store_true", help="Export ONNX from YOLOv8 first")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for export")

    args = parser.parse_args()

    # 如果需要先导出ONNX
    if args.export_onnx:
        if not args.yolo_model:
            logger.error("--yolo-model required when using --export-onnx")
            sys.exit(1)

        onnx_path = args.onnx
        if not export_onnx_from_yolov8(args.yolo_model, onnx_path, args.imgsz):
            sys.exit(1)

    # 转换为TensorRT
    converter = TensorRTConverter(args.onnx, args.output, args.precision)
    engine = converter.build_engine(args.batch_size, args.workspace)

    if engine is None:
        logger.error("Failed to build engine")
        sys.exit(1)

    # 验证引擎
    if args.verify:
        if not converter.verify_engine():
            sys.exit(1)

    logger.info("Conversion completed successfully!")
    logger.info(f"Engine saved to: {args.output}")


if __name__ == "__main__":
    main()
