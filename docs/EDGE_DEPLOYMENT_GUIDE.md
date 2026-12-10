# Jetson边缘部署完整指南

## 目录
- [概述](#概述)
- [硬件要求](#硬件要求)
- [软件要求](#软件要求)
- [部署步骤](#部署步骤)
- [模型优化](#模型优化)
- [性能调优](#性能调优)
- [故障排查](#故障排查)

## 概述

本指南提供了在NVIDIA Jetson设备上部署叉车碰撞检测系统的完整流程。系统使用TensorRT优化的YOLOv8模型，实现实时目标检测和碰撞预警。

### 系统架构

```
┌─────────────────────────────────────────┐
│         Jetson边缘设备                    │
│  ┌───────────────────────────────────┐  │
│  │  视频采集 (GStreamer/V4L2)        │  │
│  └───────────┬───────────────────────┘  │
│              ↓                           │
│  ┌───────────────────────────────────┐  │
│  │  TensorRT推理引擎                  │  │
│  │  - YOLOv8 FP16/INT8               │  │
│  │  - 实时目标检测                    │  │
│  └───────────┬───────────────────────┘  │
│              ↓                           │
│  ┌───────────────────────────────────┐  │
│  │  碰撞检测逻辑                      │  │
│  │  - 距离计算                        │  │
│  │  - 风险评估                        │  │
│  └───────────┬───────────────────────┘  │
│              ↓                           │
│  ┌───────────────────────────────────┐  │
│  │  数据同步 (MQTT)                   │  │
│  │  - 事件上报                        │  │
│  │  - 视频片段上传                    │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

## 硬件要求

### 推荐配置

#### 1. Jetson Xavier NX (推荐)
- **价格**: ¥2,500 - ¥3,000
- **性能**: 21 TOPS (INT8)
- **内存**: 8GB LPDDR4x
- **存储**: 建议128GB+ microSD或NVMe SSD
- **功耗**: 10W - 20W
- **适用场景**:
  - 单路或双路摄像头
  - 实时检测 (30+ FPS)
  - 性价比最优

#### 2. Jetson Nano (入门级)
- **价格**: ¥1,000 - ¥1,500
- **性能**: 472 GFLOPS (FP16)
- **内存**: 4GB LPDDR4
- **存储**: 建议64GB+ microSD
- **功耗**: 5W - 10W
- **适用场景**:
  - 单路摄像头
  - 较低帧率 (15-20 FPS)
  - 预算有限

#### 3. Jetson AGX Orin (高性能)
- **价格**: ¥5,000+
- **性能**: 275 TOPS (INT8)
- **内存**: 32GB/64GB LPDDR5
- **存储**: NVMe SSD
- **功耗**: 15W - 60W
- **适用场景**:
  - 多路摄像头 (4+)
  - 高分辨率实时检测
  - 复杂场景

### 外设要求

1. **摄像头**
   - USB摄像头 (USB 3.0推荐)
   - CSI摄像头 (IMX219/IMX477)
   - IP摄像头 (RTSP)
   - 分辨率: 1080p @ 30fps

2. **存储**
   - microSD卡: Class 10, UHS-I (最低64GB)
   - NVMe SSD: 推荐用于Xavier NX/Orin

3. **网络**
   - 以太网 (推荐)
   - WiFi (可选)

4. **电源**
   - Xavier NX: 5V/4A (20W)
   - Nano: 5V/2A (10W)
   - Orin: 19V/65W

## 软件要��

### 操作系统
- **JetPack SDK**: 5.0+ (推荐5.1.2)
  - Ubuntu 20.04 LTS
  - CUDA 11.4+
  - cuDNN 8.6+
  - TensorRT 8.5+

### 软件依赖
- Python 3.8+
- Docker 20.10+
- OpenCV 4.5+
- GStreamer 1.16+

## 部署步骤

### 1. 准备Jetson设备

#### 1.1 刷写JetPack系统

```bash
# 在主机上下载NVIDIA SDK Manager
# https://developer.nvidia.com/nvidia-sdk-manager

# 连接Jetson设备到主机 (USB)
# 按照SDK Manager指引刷写系统
```

#### 1.2 初始配置

```bash
# SSH登录到Jetson
ssh jetson@<jetson-ip>

# 更新系统
sudo apt update && sudo apt upgrade -y

# 安装基础工具
sudo apt install -y \
    git \
    wget \
    curl \
    nano \
    htop \
    python3-pip

# 设置最大性能模式 (Xavier NX)
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2. 克隆项目代码

```bash
cd ~
git clone https://github.com/your-org/forklift-collision-detection.git
cd forklift-collision-detection/edge_deployment
```

### 3. 运行部署脚本

```bash
# 赋予执行权限
chmod +x deploy.sh

# 运行部署脚本
./deploy.sh
```

选择 **选项1: Full installation** 进行完整安装。

### 4. 配置环境变量

编辑配置文件:

```bash
sudo nano /opt/forklift-detection/.env
```

配置内容:

```env
# 云端API配置
CLOUD_API_URL=https://your-api.example.com
CLOUD_API_KEY=your_api_key_here

# MQTT配置
MQTT_BROKER=mqtt.example.com
MQTT_PORT=8883
MQTT_USERNAME=device_001
MQTT_PASSWORD=your_password_here

# 设备配置
DEVICE_ID=jetson_warehouse_a_001
DEVICE_LOCATION=warehouse_a

# 模型配置
MODEL_PATH=/opt/forklift-detection/models/model_fp16.engine
CONFIDENCE_THRESHOLD=0.5
NMS_THRESHOLD=0.4

# 摄像头配置
CAMERA_URL=rtsp://192.168.1.100:554/stream
# 或 USB摄像头: /dev/video0

# 缓存配置
CACHE_MAX_SIZE_GB=50
CACHE_RETENTION_DAYS=7

# 日志配置
LOG_LEVEL=INFO
```

### 5. 模型转换

#### 5.1 准备ONNX模型

如果有PyTorch模型 (.pt):

```bash
# 导出为ONNX
python3 tensorrt_convert.py \
    --yolo-model /path/to/yolov8n.pt \
    --export-onnx \
    --onnx /tmp/yolov8n.onnx \
    --imgsz 640
```

#### 5.2 转换为TensorRT (FP16)

```bash
python3 tensorrt_convert.py \
    --onnx /tmp/yolov8n.onnx \
    --output /opt/forklift-detection/models/model_fp16.engine \
    --precision fp16 \
    --batch-size 1 \
    --workspace 2 \
    --verify
```

#### 5.3 转换为TensorRT (INT8) - 可选

需要准备校准数据集:

```bash
python3 quantization.py \
    --onnx /tmp/yolov8n.onnx \
    --output /opt/forklift-detection/models/model_int8.engine \
    --calibration-dir /path/to/calibration/images \
    --num-images 500 \
    --batch-size 1
```

### 6. 性能测试

```bash
python3 benchmark.py \
    --engine /opt/forklift-detection/models/model_fp16.engine \
    --images /path/to/test/images \
    --warmup 10 \
    --runs 100 \
    --output /opt/forklift-detection/logs/benchmark_results.json
```

### 7. 启动服务

#### 使用Docker (推荐)

```bash
# 构建镜像
docker build -f Dockerfile.jetson -t forklift-detection:jetson .

# 运行容器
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

# 查看日志
docker logs -f forklift-detection
```

#### 直接运行 (开发模式)

```bash
cd /opt/forklift-detection
python3 main.py
```

## 模型优化

### FP16 vs INT8 性能对比

| 模型 | 精度 | Xavier NX FPS | Nano FPS | 精度损失 |
|------|------|---------------|----------|----------|
| YOLOv8n | FP16 | 45-50 | 18-22 | 基准 |
| YOLOv8n | INT8 | 65-70 | 25-30 | <2% |
| YOLOv8s | FP16 | 30-35 | 12-15 | 基准 |
| YOLOv8s | INT8 | 45-50 | 18-22 | <2% |

### 优化建议

1. **模型选择**
   - Nano: 使用YOLOv8n + INT8
   - Xavier NX: 使用YOLOv8s + FP16
   - Orin: 使用YOLOv8m + FP16

2. **输入分辨率**
   - 640x640: 标准，平衡性能和精度
   - 480x480: 提升速度，适度降低精度
   - 320x320: 最快，精度下降明显

3. **批处理**
   - 实时场景: batch_size=1
   - 离线处理: batch_size=4-8

## 性能调优

### 系统级优化

```bash
# 设置最大性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 查看当前状态
sudo tegrastats

# 监控GPU使用率
watch -n 1 nvidia-smi
```

### 应用级优化

1. **GStreamer硬件加速**

```python
# 使用硬件解码
gst_pipeline = (
    f"rtspsrc location={rtsp_url} ! "
    "rtph264depay ! h264parse ! "
    "nvv4l2decoder ! nvvidconv ! "
    "video/x-raw,format=BGRx ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink"
)
```

2. **异步推理**

```python
# 使用CUDA流实现异步推理
context.execute_async_v2(
    bindings=bindings,
    stream_handle=stream.handle
)
```

3. **多线程处理**

```python
# 视频采集和推理分离
capture_thread = threading.Thread(target=capture_frames)
inference_thread = threading.Thread(target=run_inference)
```

## 故障排查

### 常见问题

#### 1. TensorRT构建失败

**症状**: 构建引擎时报错

**解决方案**:
```bash
# 检查TensorRT版本
dpkg -l | grep tensorrt

# 重新安装TensorRT
sudo apt install --reinstall tensorrt

# 增加workspace大小
--workspace 4  # 使用4GB
```

#### 2. 推理速度慢

**症状**: FPS低于预期

**解决方案**:
```bash
# 1. 检查性能模式
sudo nvpmodel -q

# 2. 启用最大性能
sudo nvpmodel -m 0
sudo jetson_clocks

# 3. 检查是否使用了正确的引擎
# 确保使用TensorRT引擎而非ONNX

# 4. 减小输入分辨率
--imgsz 480  # 从640降到480
```

#### 3. 内存不足

**症状**: OOM错误

**解决方案**:
```bash
# 1. 增加swap空间
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 2. 减小batch size
--batch-size 1

# 3. 使用INT8量化
# INT8模型内存占用更小
```

#### 4. 摄像头无法打开

**症状**: 无法读取视频流

**解决方案**:
```bash
# USB摄像头
ls /dev/video*
v4l2-ctl --list-devices

# CSI摄像头
gst-launch-1.0 nvarguscamerasrc ! nvoverlaysink

# RTSP流
gst-launch-1.0 rtspsrc location=rtsp://... ! decodebin ! autovideosink
```

#### 5. Docker运行失败

**症状**: 容器无法启动

**解决方案**:
```bash
# 检查NVIDIA runtime
docker run --rm --runtime nvidia nvidia/cuda:11.4.0-base nvidia-smi

# 重新安装nvidia-docker
sudo apt install nvidia-docker2
sudo systemctl restart docker

# 查看容器日志
docker logs forklift-detection
```

### 日志分析

```bash
# 查看应用日志
tail -f /opt/forklift-detection/logs/app.log

# 查看系统日志
journalctl -u forklift-detection -f

# 查看Docker日志
docker logs -f --tail 100 forklift-detection
```

### 性能监控

```bash
# 实时监控
sudo tegrastats

# GPU监控
watch -n 1 nvidia-smi

# 系统资源
htop

# 网络监控
iftop
```

## 维护和更新

### OTA更新

系统支持远程OTA更新:

```bash
# 手动触发更新检查
curl -X POST http://localhost:8080/api/check-update

# 查看更新状态
curl http://localhost:8080/api/update-status
```

### 日志轮转

```bash
# 配置logrotate
sudo nano /etc/logrotate.d/forklift-detection

# 内容:
/opt/forklift-detection/logs/*.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
}
```

### 备份和恢复

```bash
# 备份配置
tar -czf config_backup.tar.gz /opt/forklift-detection/config

# 备份模型
tar -czf models_backup.tar.gz /opt/forklift-detection/models

# 恢复
tar -xzf config_backup.tar.gz -C /
```

## 性能基准

### Xavier NX 性能数据

| 配置 | FPS | 延迟 | 功耗 | 内存 |
|------|-----|------|------|------|
| YOLOv8n FP16 640x640 | 48 | 21ms | 12W | 2.1GB |
| YOLOv8n INT8 640x640 | 68 | 15ms | 11W | 1.8GB |
| YOLOv8s FP16 640x640 | 32 | 31ms | 14W | 2.8GB |
| YOLOv8s INT8 640x640 | 48 | 21ms | 13W | 2.3GB |

### Nano 性能数据

| 配置 | FPS | 延迟 | 功耗 | 内存 |
|------|-----|------|------|------|
| YOLOv8n FP16 640x640 | 20 | 50ms | 8W | 1.9GB |
| YOLOv8n INT8 640x640 | 28 | 36ms | 7W | 1.6GB |
| YOLOv8n FP16 480x480 | 32 | 31ms | 8W | 1.7GB |

## 参考资源

- [NVIDIA Jetson官方文档](https://developer.nvidia.com/embedded/jetson)
- [TensorRT开发指南](https://docs.nvidia.com/deeplearning/tensorrt/)
- [YOLOv8文档](https://docs.ultralytics.com/)
- [GStreamer文档](https://gstreamer.freedesktop.org/documentation/)

## 技术支持

如遇问题，请联系:
- 技术支持邮箱: support@example.com
- GitHub Issues: https://github.com/your-org/forklift-collision-detection/issues
