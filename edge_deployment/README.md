# Edge Deployment - 边缘部署方案

本目录包含NVIDIA Jetson边缘设备的完整部署方案，用于叉车碰撞检测系统。

## 📁 目录结构

```
edge_deployment/
├── tensorrt_convert.py      # TensorRT模型转换脚本
├── quantization.py           # INT8量化脚本
├── benchmark.py              # 性能基准测试
├── deploy.sh                 # 一键部署脚本
├── Dockerfile.jetson         # Jetson Docker镜像
├── requirements.txt          # Python依赖
└── README.md                 # 本文件
```

## 🚀 快速开始

### 1. 准备Jetson设备

参考 [Jetson设置指南](../docs/JETSON_SETUP.md) 完成设备初始化。

### 2. 运行部署脚本

```bash
cd edge_deployment
chmod +x deploy.sh
./deploy.sh
```

选择 **选项1: Full installation** 进行完整安装。

### 3. 转换模型

```bash
# 从YOLOv8导出ONNX
python3 tensorrt_convert.py \
    --yolo-model /path/to/yolov8n.pt \
    --export-onnx \
    --onnx /tmp/yolov8n.onnx \
    --imgsz 640

# 转换为TensorRT FP16
python3 tensorrt_convert.py \
    --onnx /tmp/yolov8n.onnx \
    --output /opt/forklift-detection/models/model_fp16.engine \
    --precision fp16 \
    --verify
```

### 4. 性能测试

```bash
python3 benchmark.py \
    --engine /opt/forklift-detection/models/model_fp16.engine \
    --images /path/to/test/images \
    --runs 100
```

### 5. 启动服务

```bash
docker run -d \
    --name forklift-detection \
    --restart unless-stopped \
    --runtime nvidia \
    --network host \
    -v /opt/forklift-detection/models:/opt/forklift-detection/models \
    -v /opt/forklift-detection/config:/opt/forklift-detection/config \
    -v /opt/forklift-detection/logs:/opt/forklift-detection/logs \
    --env-file /opt/forklift-detection/.env \
    forklift-detection:jetson
```

## 📊 性能预估

### Jetson Xavier NX

| 模型 | 精度 | 分辨率 | FPS | 延迟 | 内存 | 功耗 |
|------|------|--------|-----|------|------|------|
| YOLOv8n | FP16 | 640x640 | 48 | 21ms | 2.1GB | 12W |
| YOLOv8n | INT8 | 640x640 | 68 | 15ms | 1.8GB | 11W |
| YOLOv8s | FP16 | 640x640 | 32 | 31ms | 2.8GB | 14W |
| YOLOv8s | INT8 | 640x640 | 48 | 21ms | 2.3GB | 13W |

### Jetson Nano

| 模型 | 精度 | 分辨率 | FPS | 延迟 | 内存 | 功耗 |
|------|------|--------|-----|------|------|------|
| YOLOv8n | FP16 | 640x640 | 20 | 50ms | 1.9GB | 8W |
| YOLOv8n | INT8 | 640x640 | 28 | 36ms | 1.6GB | 7W |
| YOLOv8n | FP16 | 480x480 | 32 | 31ms | 1.7GB | 8W |

### Jetson AGX| 模型 | 精度 | 分辨率 | FPS | 延迟 | 内存 | 功耗 |
|------|------|--------|-----|------|------|------|
| YOLOv8n | FP16 | 640x640 | 150 | 7ms | 2.0GB | 18W |
| YOLOv8n | INT8 | 640x640 | 220 | 5ms | 1.7GB | 16W |
| YOLOv8m | FP16 | 640x640 | 95 | 11ms | 4.2GB | 25W |

## 🔧 脚本说明

### tensorrt_convert.py

将ONNX模型转换为TensorRT引擎。

**功能**:
- 支持FP32/FP16/INT8精度
- 自动优化配置
- 支持从YOLOv8直接导出
- 引擎验证

**使用示例**:
```bash
# FP16转换
python3 tensorrt_convert.py \
    --onnx model.onnx \
    --output model_fp16.engine \
    --precision fp16 \
    --batch-size 1 \
    --workspace 2 \
    --verify

# 从YOLOv8导出并转换
python3 tensorrt_convert.py \
    --yolo-model yolov8n.pt \
    --export-onnx \
    --onnx model.onnx \
    --output model_fp16.engine \
    --precision fp16
```

### quantization.py

INT8量化脚本，提供更高性能。

**功能**:
- INT8量化校准
- 自动数据集准备
- 校准缓存管理

**使用示例**:
```bash
python3 quantization.py \
    --onnx model.onnx \
    --output model_int8.engine \
    --calibration-dir /path/to/images \
    --num-images 500
```

**注意**: INT8量化需要500-1000张代表性图像用于校准。

### benchmark.py

性能基准测试工具。

**功能**:
- 延迟测试 (平均/中位数/P95/P99)
- 吞吐量测试 (FPS)
- 系统信息收集
- 结果导出 (JSON)

**使用示例**:
```bash
python3 benchmark.py \
    --engine model_fp16.engine \
    --images /path/to/test/images \
    --warmup 10 \
    --runs 100 \
    --output benchmark_results.json
```

### deploy.sh

一键部署脚本，交互式菜单。

**功能**:
- 环境检查
- 依赖安装
- Docker镜像构建
- 模型转换
- 服务启动

**使用示例**:
```bash
./deploy.sh
# 选择相应的菜单选项
```

## 🐳 Docker部署

### 构建镜像

```bash
docker build -f Dockerfile.jetson -t forklift-detection:jetson .
```

### 运行容器

```bash
docker run -d \
    --name forklift-detection \
    --restart unless-stopped \
    --runtime nvidia \
    --network host \
    -v /opt/forklift-detection/models:/opt/forklift-detection/models \
    -v /opt/forklift-detection/config:/opt/forklift-detection/config \
    -v /opt/forklift-detection/logs:/opt/forklift-detection/logs \
    -v /opt/forklift-detection/cache:/opt/forklift-detection/cache \
    --env-file /opt/forklift-detection/.env \
    forklift-detection:jetson
```

### 管理容器

```bash
# 查看日志
docker logs -f forklift-detection

# 停止容器
docker stop forklift-detection

# 重启容器
docker restart forklift-detection

# 进入容器
docker exec -it forklift-detection bash
```

## 📝 配置说明

### 环境变量 (.env)

```env
# 云端API
CLOUD_API_URL=https://api.example.com
CLOUD_API_KEY=your_api_key

# MQTT
MQTT_BROKER=mqtt.example.com
MQTT_PORT=8883
MQTT_USERNAME=device_001
MQTT_PASSWORD=your_password

# 设备
DEVICE_ID=jetson_001
DEVICE_LOCATION=warehouse_a

# 模型
MODEL_PATH=/opt/forklift-detection/models/model_fp16.engine
CONFIDENCE_THRESHOLD=0.5
NMS_THRESHOLD=0.4

# 摄像头
CAMERA_URL=rtsp://192.168.1.100:554/stream

# 缓存
CACHE_MAX_SIZE_GB=50
CACHE_RETENTION_DAYS=7
```

## 🔍 故障排查

### TensorRT构建失败

```bash
# 检查TensorRT版本
dpkg -l | grep tensorrt

# 增加workspace大小
--workspace 4
```

### 推理速度慢

```bash
# 启用最大性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 检查是否使用TensorRT引擎
# 确保不是使用ONNX直接推理
```

### 内存不足

```bash
# 增加swap
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 使用INT8量化
# INT8模型内存占用更小
```

### 摄像头无法打开

```bash
# USB摄像头
ls /dev/video*
v4l2-ctl --list-devices

# RTSP流
gst-launch-1.0 rtspsrc location=rtsp://... ! decodebin ! autovideosink
```

## 📚 相关文档

- [边缘部署完整指南](../docs/EDGE_DEPLOYMENT_GUIDE.md) - 详细部署流程
- [Jetson设置指南](../docs/JETSON_SETUP.md) - 设备初始化
- [设备选型建议](../docs/DEVICE_SELECTION.md) - 硬件选择

## 🎯 优化建议

### 模型选择
- **Nano**: YOLOv8n + INT8
- **Xavier NX**: YOLOv8s + FP16 (推荐)
- **Orin**: YOLOv8m + FP16

### 分辨率选择
- **640x640**: 标准，平衡性能和精度
- **480x480**: 提升速度，适度降低精度
- **320x320**: 最快，精度下降明显

### 系统优化
```bash
# 最大性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 监控状态
sudo tegrastats
```

## 📞 技术支持

如遇问题，请参考:
- [故障排查指南](../docs/EDGE_DEPLOYMENT_GUIDE.md#故障排查)
- GitHub Issues: https://github.com/your-org/forklift-collision-detection/issues
- 邮箱: support@example.com

## 📄 许可证

本项目采用 MIT 许可证。
