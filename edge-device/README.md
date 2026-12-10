# 边缘计算设备部署

本目录包含叉车碰撞检测系统的边缘计算部署方案，支持NVIDIA Jetson系列设备。

## 目录结构

```
edge-device/
├── deployment/          # 部署脚本
│   ├── deploy.sh       # 一键部署脚本
│   └── uninstall.sh    # 卸载脚本
├── cache/              # 缓存管理
│   └── video_cache.py  # 视频缓存管理器
├── sync/               # 数据同步
│   └── data_sync.py    # 边缘-云端同步服务
├── device-manager/     # 设备管理
│   └── device_manager.py  # 设备管理与OTA更新
├── docs/               # 文档
│   ├── hardware-selection.md    # 硬件选型指南
│   ├── model-optimization.md    # 模型轻量化方案
│   └── deployment-guide.md      # 部署指南
├── docker-compose.yml  # Docker编排配置
├── Dockerfile          # Docker镜像定义
├── requirements.txt    # Python依赖
└── README.md          # 本文件
```

## 快速开始

### 1. 硬件准备

推荐配置（标准型）：
- **设备**: NVIDIA Jetson Xavier NX
- **摄像头**: 2-4路 1080p IP摄像头
- **存储**: 512GB NVMe SSD
- **网络**: 千兆以太网 + 4G备份

详见 [硬件选型指南](docs/hardware-selection.md)

### 2. 系统部署

#### 方式A: 一键部署（推荐）

```bash
# 下载部署脚本
wget https://raw.githubusercontent.com/your-org/forklift-detection/main/edge-device/deployment/deploy.sh

# 执行部署（需要root权限）
sudo bash deploy.sh edge-001

# edge-001 是设备ID，请根据实际情况修改
```

#### 方式B: Docker部署

```bash
# 克隆代码
git clone https://github.com/your-org/forklift-detection.git
cd forklift-detection/edge-device

# 配置环境变量
cp .env.example .env
nano .env  # 编辑API密钥等配置

# 启动服务
docker-compose up -d

# 查看日志
docker-compose logs -f edge-inference
```

### 3. 配置摄像头

编辑 `config/cameras.yaml`:

```yaml
cameras:
  - id: "cam-001"
    name: "Main Entrance"
    rtsp_url: "rtsp://admin:password@192.168.1.101:554/stream1"
    resolution: "1920x1080"
    fps: 30
    enabled: true
```

### 4. 验证部署

```bash
# 检查服务状态
sudo systemctl status forklift-detection

# 查看实时日志
sudo journalctl -u forklift-detection -f

# 检查GPU使用情况
tegrastats

# 或使用jtop
sudo jtop
```

## 核心功能

### 1. 视频缓存管理

- 本地缓存7天视频数据
- 自动清理过期片段
- 支持断点续传
- 智能存储管理

```python
from cache.video_cache import VideoCache

cache = VideoCache(
    cache_dir="/opt/forklift-detection/cache",
    max_size_gb=100,
    retention_days=7
)

# 保存视频片段
segment_id = cache.save_video_segment(
    camera_id="cam-001",
    timestamp=time.time(),
    video_data=video_bytes,
    metadata={"collision": True}
)
```

### 2. 数据同步服务

- 优先级队列（碰撞事件优先）
- 网络自适应（在线/离线/慢速）
- 断点续传支持
- 批量同步积压数据

```python
from sync.data_sync import DataSyncService, SyncPriority

sync_service = DataSyncService(config, video_cache, metadata_cache)

# 同步检测结果
sync_service.sync_detection_result({
    'collision_detected': True,
    'distance': 1.5,
    'segment_id': segment_id
})
```

### 3. 设备管理与OTA

- 设备注册与健康监控
- 远程配置更新
- OTA固件升级
- 自动回滚机制

```python
from device_manager.device_manager import DeviceManager, OTAUpdateManager

device_mgr = DeviceManager(config)

# 报告健康状态
health_data = device_mgr.report_health()

# 检查更新
update_info = device_mgr.check_for_updates()
if update_info:
    update_file = device_mgr.download_update(update_info)
    device_mgr.install_update(update_file)
```

## 模型优化

系统使用TensorRT优化的YOLOv8n模型：

- **格式**: TensorRT INT8
- **输入**: 640x640
- **性能**: 65+ FPS (Jetson Xavier NX)
- **精度**: 36.5 mAP (损失<1%)

详见 [模型优化方案](docs/model-optimization.md)

## 监控与维护

### 系统监控

```bash
# GPU监控
watch -n 1 tegrastats

# 或使用jtop（更友好）
sudo pip install jetson-stats
sudo jtop

# 磁盘使用
df -h /opt/forklift-detection/cache

# 内存使用
free -h

# 服务日志
sudo journalctl -u forklift-detection -f
```

### 健康检查

系统每5分钟自动执行健康检查：
- 服务状态检查
- 磁盘空间检查（>80%自动清理）
- 内存使用检查（>90%重启服务）

手动执行：
```bash
sudo /opt/forklift-detection/scripts/health-check.sh
```

### 性能调优

```bash
# 最大性能模式（Jetson Xavier NX）
sudo nvpmodel -m 0
sudo jetson_clocks

# 节能模式（10W）
sudo nvpmodel -m 2

# 查看当前模式
sudo nvpmodel -q
```

## 故障排查

### 推理速度慢

1. 检查GPU使用率: `tegrastats`
2. 确认使用TensorRT: `grep "TensorRT" /opt/forklift-detection/logs/app.log`
3. 检查性能模式: `sudo nvpmodel -q`

### 网络连接问题

1. 测试云端连接: `curl -I https://api.forklift-detection.com/health`
2. 测试MQTT: `mosquitto_sub -h mqtt.forklift-detection.com -t test`
3. 检查网络接口: `ip addr show`

### 摄像头无法连接

1. 测试RTSP流: `ffplay rtsp://admin:password@192.168.1.101:554/stream1`
2. 检查网络: `ping 192.168.1.101`
3. 查看日志: `tail -f /opt/forklift-detection/logs/app.log | grep camera`

## 安全建议

1. **修改默认密码**: 部署后立即修改系统和摄像头密码
2. **使用环境变量**: API密钥等敏感信息存储在`.env`文件中
3. **配置防火墙**: 仅开放必要端口
4. **定期更新**: 启用OTA自动更新

```bash
# 配置防火墙
sudo ufw enable
sudo ufw allow 22/tcp
sudo ufw allow 1883/tcp
sudo ufw allow 8883/tcp
```

## 批量部署

对于多设备部署，建议：

1. 配置一台标准设备
2. 创建系统镜像
3. 批量刷写到其他设备
4. 使用自动化脚本配置设备ID

```bash
# 创建镜像
sudo dd if=/dev/mmcblk0 of=/mnt/usb/jetson-image.img bs=4M status=progress
gzip /mnt/usb/jetson-image.img

# 恢复镜像到新设备
sudo dd if=/mnt/usb/jetson-image.img.gz of=/dev/mmcblk0 bs=4M status=progress

# 配置设备ID
sudo bash setup-device.sh edge-002 "Warehouse B - Zone 1"
```

## 技术支持

- **文档**: https://docs.forklift-detection.com
- **问题反馈**: support@forklift-detection.com
- **社区论坛**: https://forum.forklift-detection.com
- **GitHub**: https://github.com/your-org/forklift-detection

## 许可证

Copyright © 2024 Forklift Detection Team. All rights reserved.
