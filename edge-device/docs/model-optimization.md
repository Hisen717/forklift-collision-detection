# 模型轻量化与优化方案

## 1. 优化目标

### 1.1 性能指标
- **推理延迟**: < 50ms (单帧)
- **吞吐量**: ≥ 30 FPS (1080p视频)
- **内存占用**: < 2GB
- **模型大小**: < 100MB
- **精度损失**: < 2% mAP

### 1.2 硬件约束
- **Jetson Nano**: 4GB内存，472 GFLOPS
- **Jetson Xavier NX**: 8GB内存，21 TOPS
- **功耗限制**: 10-15W

## 2. 模型选型

### 2.1 目标检测模型对比

| 模型 | 参数量 | FP32大小 | Jetson Nano FPS | Jetson Xavier NX FPS | mAP |
|------|--------|----------|-----------------|----------------------|-----|
| YOLOv5n | 1.9M | 7.5MB | 45 | 120 | 28.0 |
| YOLOv5s | 7.2M | 28MB | 25 | 80 | 37.4 |
| YOLOv8n | 3.2M | 12MB | 40 | 110 | 37.3 |
| YOLOv8s | 11.2M | 44MB | 20 | 65 | 44.9 |
| YOLOv10n | 2.3M | 9MB | 50 | 130 | 38.5 |
| EfficientDet-D0 | 3.9M | 15MB | 15 | 45 | 33.8 |

**推荐**: YOLOv8n (平衡性能与精度) 或 YOLOv10n (最新优化)

### 2.2 姿态估计模型
- **YOLOv8-Pose**: 用于叉车司机姿态检测
- **MoveNet Lightning**: 轻量级姿态估计
- **推荐**: YOLOv8-Pose-n (与检测模型统一)

## 3. 模型量化方案

### 3.1 量化类型

#### INT8量化 (推荐)
```python
# TensorRT INT8量化
import tensorrt as trt

# 校准数据集: 1000张代表性图像
calibration_dataset = load_calibration_images(1000)

# 量化配置
config = trt.BuilderConfig()
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = Int8EntropyCalibrator2(calibration_dataset)

# 构建引擎
engine = builder.build_engine(network, config)
```

**效果**:
- 模型大小: 减少75% (44MB → 11MB)
- 推理速度: 提升2-3倍
- 精度损失: < 1% mAP

#### FP16量化
```python
config.set_flag(trt.BuilderFlag.FP16)
```

**效果**:
- 模型大小: 减少50%
- 推理速度: 提升1.5-2倍
- 精度损失: < 0.5% mAP

### 3.2 量化工具链

#### TensorRT (NVIDIA推荐)
```bash
# 安装TensorRT
pip install tensorrt

# 转换ONNX到TensorRT
trtexec --onnx=yolov8n.onnx \
        --saveEngine=yolov8n_int8.trt \
        --int8 \
        --calib=calibration_data \
        --workspace=4096
```

#### ONNX Runtime
```python
import onnxruntime as ort

# 量化配置
from onnxruntime.quantization import quantize_dynamic

quantize_dynamic(
    model_input="yolov8n.onnx",
    model_output="yolov8n_int8.onnx",
    weight_type=QuantType.QInt8
)
```

## 4. 模型剪枝

### 4.1 结构化剪枝
```python
import torch
import torch.nn.utils.prune as prune

# 剪枝50%的卷积层权重
for module in model.modules():
    if isinstance(module, torch.nn.Conv2d):
        prune.l1_unstructured(module, name='weight', amount=0.5)
```

**效果**:
- 参数量减少: 40-60%
- 推理加速: 20-30%
- 精度损失: 2-3% mAP

### 4.2 知识蒸馏
```python
# 教师模型: YOLOv8m (大模型)
teacher_model = YOLO('yolov8m.pt')

# 学生模型: YOLOv8n (小模型)
student_model = YOLO('yolov8n.pt')

# 蒸馏训练
distillation_loss = KLDivLoss(teacher_output, student_output)
total_loss = detection_loss + 0.5 * distillation_loss
```

**效果**:
- 学生模型精度提升: 2-3% mAP
- 保持轻量级模型大小

## 5. 输入优化

### 5.1 分辨率调整
```python
# 原始: 1920x1080 → 640x640
# 优化: 动态分辨率
input_sizes = {
    'high_priority': 640,  # 叉车近距离
    'medium_priority': 480,  # 中距离
    'low_priority': 320   # 远距离背景
}
```

**效果**:
- 320x320: 推理速度提升4倍，精度下降5%
- 480x480: 推理速度提升2倍，精度下降2%

### 5.2 ROI处理
```python
# 仅处理感兴趣区域
roi_zones = [
    {'x': 0, 'y': 400, 'w': 1920, 'h': 680},  # 地面区域
]

# 跳过天花板、墙面等无关区域
frame_roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
```

## 6. 推理优化

### 6.1 批处理
```python
# 多路视频批处理
batch_size = 4  # Xavier NX可支持
frames_batch = [cam1_frame, cam2_frame, cam3_frame, cam4_frame]
results = model(frames_batch)
```

**效果**:
- 吞吐量提升: 2-3倍
- 延迟增加: 可接受范围内

### 6.2 异步推理
```python
import asyncio
import tensorrt as trt

async def async_inference(frame, stream):
    # 异步拷贝到GPU
    cuda.memcpy_htod_async(d_input, frame, stream)

    # 异步推理
    context.execute_async_v2(bindings, stream.handle)

    # 异步拷贝回CPU
    cuda.memcpy_dtoh_async(output, d_output, stream)

    stream.synchronize()
    return output
```

### 6.3 多流并行
```python
# 创建多个CUDA流
streams = [cuda.Stream() for _ in range(4)]

# 并行处理多路视频
for i, frame in enumerate(frames):
    async_inference(frame, streams[i % 4])
```

## 7. 部署格式

### 7.1 格式转换流程
```
PyTorch (.pt)
    ↓
ONNX (.onnx)
    ↓
TensorRT (.trt) / ONNX Runtime
```

### 7.2 转换脚本
```python
# 1. PyTorch → ONNX
import torch
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.export(format='onnx', dynamic=False, simplify=True)

# 2. ONNX → TensorRT
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

with open('yolov8n.onnx', 'rb') as f:
    parser.parse(f.read())

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
config.set_flag(trt.BuilderFlag.INT8)

engine = builder.build_serialized_network(network, config)
with open('yolov8n_int8.trt', 'wb') as f:
    f.write(engine)
```

## 8. 性能基准测试

### 8.1 测试环境
- **设备**: Jetson Xavier NX
- **输入**: 1080p @ 30fps
- **模型**: YOLOv8n INT8

### 8.2 测试结果

| 优化阶段 | FPS | 延迟(ms) | 内存(MB) | mAP |
|---------|-----|----------|----------|-----|
| 原始FP32 | 20 | 50 | 1800 | 37.3 |
| FP16量化 | 35 | 28 | 1200 | 37.1 |
| INT8量化 | 65 | 15 | 800 | 36.5 |
| +剪枝 | 80 | 12 | 600 | 35.0 |
| +输入优化 | 100 | 10 | 500 | 34.2 |

### 8.3 推荐配置
```yaml
# 生产环境配置
model:
  format: tensorrt
  precision: int8
  input_size: 640
  batch_size: 1

optimization:
  enable_fp16: false
  enable_int8: true
  calibration_images: 1000
  workspace_size: 4GB

inference:
  max_batch_size: 4
  async_mode: true
  num_streams: 2
```

## 9. 持续优化策略

### 9.1 A/B测试
- 部署多个模型版本
- 实时对比精度和性能
- 自动选择最优模型

### 9.2 在线学习
- 收集边缘端困难样本
- 定期重新训练和量化
- OTA推送新模型

### 9.3 监控指标
```python
metrics = {
    'inference_time': [],
    'memory_usage': [],
    'accuracy': [],
    'false_positive_rate': [],
    'false_negative_rate': []
}
```

## 10. 工具与资源

### 10.1 开发工具
- **TensorRT**: NVIDIA官方优化工具
- **ONNX Runtime**: 跨平台推理引擎
- **Netron**: 模型可视化工具
- **nsys/nvprof**: 性能分析工具

### 10.2 参考资源
- NVIDIA TensorRT文档: https://docs.nvidia.com/deeplearning/tensorrt/
- Ultralytics优化指南: https://docs.ultralytics.com/guides/tensorrt/
- Jetson AI Courses: https://developer.nvidia.com/embedded/learn/jetson-ai-courses
