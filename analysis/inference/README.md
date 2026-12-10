# Optimized Inference Engine

端到端推理引擎，满足5-15秒准实时响应要求。

## 功能特性

### 1. 模型优化
- **量化支持**: INT8/FP16量化，减少模型大小和推理时间
- **ONNX导出**: 导出为ONNX格式，使用ONNX Runtime加速
- **TensorRT支持**: 可选TensorRT加速（需要GPU）

### 2. 推理加速
- **批处理推理**: 批量处理多帧，提高吞吐量
- **异步推理管道**: 解耦帧捕获、预处理、推理和后处理
- **多线程处理**: 并行处理多个任务

### 3. 缓存策略
- **特征缓存**: 缓存中间特征，避免重复计算
- **结果缓存**: 缓存推理结果，快速响应相似帧
- **LRU淘汰**: 自动淘汰旧缓存

### 4. 性能监控
- **实时监控**: 监控推理时间、吞吐量、延迟
- **瓶颈分析**: 自动识别性能瓶颈
- **统计报告**: 生成详细性能报告

### 5. REST API
- **FastAPI服务**: 提供REST API接口
- **单帧推理**: 支持单张图片推理
- **视频推理**: 支持视频文件批量推理
- **健康检查**: 提供健康检查和统计接口

## 安装

```bash
cd analysis/inference
pip install -r requirements.txt
```

## 使用方法

### 1. 单帧推理

```python
from engine import OptimizedInferenceEngine
import cv2

# 初始化引擎
engine = OptimizedInferenceEngine(
    model_path="path/to/model.pt",
    device="cuda",
    use_onnx=True,
    quantization="int8",
    cache_enabled=True
)

# 加载图片
frame = cv2.imread("image.jpg")

# 推理
result = engine.infer(frame, timestamp=0.0)
print(f"检测到 {len(result['detections'])} 个对象")
print(f"推理时间: {result['inference_time']*1000:.2f} ms")
```

### 2. 视频批处理

```python
from engine import OptimizedInferenceEngine
from batch_processor import BatchProcessor

# 初始化
engine = OptimizedInferenceEngine(model_path="model.pt", device="cuda")
processor = BatchProcessor(batch_size=8, max_workers=4)

# 处理视频
results = processor.process_video(
    video_path="video.mp4",
    inference_fn=lambda f, t: engine.infer(f, t),
    frame_skip=1
)

print(f"处理了 {len(results)} 帧")
```

### 3. 异步推理管道

```python
from engine import OptimizedInferenceEngine
from async_pipeline import AsyncInferencePipeline
import cv2

# 初始化
engine = OptimizedInferenceEngine(model_path="model.pt", device="cuda")
pipeline = AsyncInferencePipeline(engine, max_queue_size=32, num_workers=2)
pipeline.start()

# 处理视频流
cap = cv2.VideoCapture("video.mp4")
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 提交帧
    pipeline.submit(frame, timestamp=float(frame_idx))

    # 获取结果（非阻塞）
    result = pipeline.get_result(timeout=0.01)
    if result:
        print(f"帧 {frame_idx}: {len(result['detections'])} 个检测")

    frame_idx += 1

cap.release()
pipeline.stop()

# 统计信息
stats = pipeline.get_stats()
print(f"处理帧数: {stats['frames_processed']}")
print(f"平均延迟: {stats['avg_latency']*1000:.2f} ms")
```

### 4. FastAPI服务

```python
from api import run_api

# 启动API服务
run_api(
    model_path="model.pt",
    host="0.0.0.0",
    port=8000,
    device="cuda",
    use_onnx=True,
    quantization="int8"
)
```

或使用命令行:

```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

API端点:
- `POST /infer/frame`: 单帧推理
- `POST /infer/video`: 视频推理
- `GET /stats`: 获取统计信息
- `GET /health`: 健康检查
- `POST /cache/clear`: 清除缓存

## 性能测试

```bash
python test_performance.py \
    --model path/to/model.pt \
    --device cuda \
    --onnx \
    --quantization int8 \
    --video path/to/test_video.mp4
```

测试内容:
- 单帧推理性能
- 批处理推理性能
- 异步管道性能
- 视频处理性能
- 瓶颈分析

## 性能优化建议

### 达到5-15秒目标

对于30秒视频（约900帧@30fps）:
- **目标**: 5-15秒处理时间
- **要求**: 60-180 fps吞吐量

优化策略:
1. **使用ONNX + INT8量化**: 2-3x加速
2. **批处理推理**: batch_size=8-16
3. **跳帧处理**: frame_skip=2-3（处理每2-3帧）
4. **异步管道**: 并行处理
5. **GPU加速**: 使用CUDA/TensorRT

### 配置建议

**高性能配置** (GPU):
```python
engine = OptimizedInferenceEngine(
    model_path="model.pt",
    device="cuda",
    use_onnx=True,
    use_tensorrt=True,  # 需要TensorRT
    quantization="int8",
    cache_enabled=True,
    batch_size=16
)
```

**平衡配置** (GPU):
```python
engine = OptimizedInferenceEngine(
    model_path="model.pt",
    device="cuda",
    use_onnx=True,
    quantization="int8",
    cache_enabled=True,
    batch_size=8
)
```

**CPU配置**:
```python
engine = OptimizedInferenceEngine(
    model_path="model.pt",
    device="cpu",
    use_onnx=True,
    quantization="int8",
    cache_enabled=True,
    batch_size=4
)
```

## 架构说明

```
OptimizedInferenceEngine
├── ModelQuantizer (INT8/FP16量化)
├── ONNXExporter (ONNX导出和优化)
├── InferenceCache (多级缓存)
├── BatchProcessor (批处理)
├── AsyncInferencePipeline (异步管道)
└── PerformanceMonitor (性能监控)
```

## 性能指标

预期性能（NVIDIA RTX 3090）:
- **单帧推理**: 10-20 ms
- **批处理吞吐量**: 100-200 fps
- **视频处理**: 30秒视频 < 10秒
- **GPU内存**: < 4GB

## 注意事项

1. **首次运行**: 首次运行会导出ONNX模型，需要额外时间
2. **缓存预热**: 缓存需要预热，首次推理较慢
3. **GPU内存**: 批处理会增加GPU内存使用
4. **TensorRT**: TensorRT需要单独安装，且首次运行需要构建引擎

## 故障排除

### ONNX导出失败
- 检查PyTorch和ONNX版本兼容性
- 尝试降低opset版本

### GPU内存不足
- 减小batch_size
- 使用FP16代替INT8
- 减小输入图像尺寸

### 推理速度慢
- 检查是否使用GPU
- 启用ONNX Runtime
- 启用量化
- 增加batch_size
- 使用异步管道

## 下一步

- [ ] 添加TensorRT支持
- [ ] 实现模型蒸馏
- [ ] 添加动态批处理
- [ ] 支持多GPU推理
- [ ] 添加模型版本管理
