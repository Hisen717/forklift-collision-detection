# 边缘设备部署指南

## 1. 部署架构

```
┌─────────────────────────────────────────────────────────┐
│                    边缘设备节点                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  视频采集    │→ │  AI推理引擎  │→ │  结果缓存    │  │
│  │  (RTSP)      │  │  (TensorRT)  │  │  (Redis)     │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│         ↓                  ↓                  ↓          │
│  ┌──────────────────────────────────────────────────┐  │
│  │           数据同步服务 (MQTT/HTTP)                │  │
│  └──────────────────────────────────────────────────┘  │
│                          ↓                              │
└──────────────────────────┼──────────────────────────────┘
                           ↓
                    ┌──────────────┐
                    │   云端平台   │
                    │  (Backend)   │
                    └──────────────┘
```

## 2. 系统环境准备

### 2.1 Jetson设备初始化

#### 刷写系统镜像
```bash
# 下载JetPack SDK Manager
# https://developer.nvidia.com/jetpack-sdk-46

# 或使用SD卡镜像 (Jetson Nano)
# 1. 下载镜像: https://developer.nvidia.com/jetson-nano-sd-card-image
# 2. 使用Etcher刷写到SD卡
# 3. 插入Jetson Nano启动
```

#### 系统配置
```bash
# 更新系统
sudo apt update && sudo apt upgrade -y

# 设置时区
sudo timedatectl set-timezone Asia/Shanghai

# 配置主机名
sudo hostnamectl set-hostname edge-device-001

# 禁用图形界面 (节省资源)
sudo systemctl set-default multi-user.target

# 设置性能模式 (Jetson Xavier NX)
sudo nvpmodel -m 0  # 最大性能模式
sudo jetson_clocks   # 锁定最高频率
```

### 2.2 安装依赖

#### Docker环境
```bash
# Docker已预装在JetPack中，检查版本
docker --version

# 添加用户到docker组
sudo usermod -aG docker $USER
newgrp docker

# 安装docker-compose
sudo apt install docker-compose -y
```

#### Python环境
```bash
# 安装Python 3.8+
sudo apt install python3.8 python3-pip -y

# 创建虚拟环境
python3 -m venv /opt/forklift-detection
source /opt/forklift-detection/bin/activate

# 安装基础库
pip install --upgrade pip
pip install numpy opencv-python pyyaml requests paho-mqtt
```

#### CUDA与TensorRT
```bash
# JetPack已包含CUDA和TensorRT，验证安装
nvcc --version
dpkg -l | grep TensorRT

# 安装Python绑定
pip install pycuda
pip install tensorrt  # 或使用JetPack自带版本
```

### 2.3 网络配置

#### 静态IP设置
```bash
# 编辑网络配置
sudo nano /etc/netplan/01-netcfg.yaml
```

```yaml
network:
  version: 2
  renderer: networkd
  ethernets:
    eth0:
      dhcp4: no
      addresses:
        - 192.168.1.100/24
      gateway4: 192.168.1.1
      nameservers:
        addresses: [8.8.8.8, 114.114.114.114]
```

```bash
# 应用配置
sudo netplan apply
```

#### 4G/5G模块配置
```bash
# 安装ModemManager
sudo apt install modemmanager network-manager -y

# 配置APN
nmcli connection add type gsm ifname '*' con-name 4g-backup \
  apn "cmnet" user "" password ""

# 设置为备用连接
nmcli connection modify 4g-backup connection.autoconnect-priority -10
```

## 3. 应用部署

### 3.1 目录结构
```
/opt/forklift-detection/
├── models/              # AI模型文件
│   ├── yolov8n_int8.trt
│   └── config.yaml
├── cache/               # 本地缓存
│   ├── videos/          # 视频片段
│   └── metadata/        # 元数据
├── logs/                # 日志文件
├── config/              # 配置文件
│   ├── device.yaml
│   ├─cameras.yaml
│   └── sync.yaml
└── app/                 # 应用代码
    ├── inference/
    ├── cache/
    ├── sync/
    └── device-manager/
```

### 3.2 Docker部署 (推荐)

#### Dockerfile
```dockerfile
FROM nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY app/ ./app/
COPY models/ ./models/
COPY config/ ./config/

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

# 启动脚本
CMD ["python", "app/main.py"]
```

#### docker-compose.yml
```yaml
version: '3.8'

services:
  inference:
    build: .
    runtime: nvidia
    privileged: true
    volumes:
      - /opt/forklift-detection/models:/app/models
      - /opt/forklift-detection/cache:/app/cache
      - /opt/forklift-detection/logs:/app/logs
      - /opt/forklift-detection/config:/app/config
    environment:
      - DEVICE_ID=edge-001
      - CLOUD_API_URL=https://api.example.com
      - MQTT_BROKER=mqtt.example.com
    restart: unless-stopped
    network_mode: host

  redis:
    image: redis:7-alpine
    volumes:
      - redis-data:/data
    restart: unless-stopped
    ports:
      - "6379:6379"

  mosquitto:
    image: eclipse-mosquitto:2
    volumes:
      - ./mosquitto.conf:/mosquitto/config/mosquitto.conf
      - mosquitto-data:/mosquitto/data
    restart: unless-stopped
    ports:
      - "1883:1883"

volumes:
  redis-data:
  mosquitto-data:
```

#### 启动服务
```bash
cd /opt/forklift-detection
docker-compose up -d

# 查看日志
docker-compose logs -f inference
```

### 3.3 原生部署

#### 安装应用
```bash
# 克隆代码
cd /opt/forklift-detection
git clone https://github.com/your-org/forklift-detection.git app

# 安装依赖
pip install -r app/requirements.txt

# 下载模型
cd models
wget https://your-cdn.com/models/yolov8n_int8.trt
```

#### 配置systemd服务
```bash
sudo nano /etc/systemd/system/forklift-detection.service
```

```ini
[Unit]
Description=Forklift Collision Detection Service
After=network.target

[Service]
Type=simple
User=jetson
WorkingDirectory=/opt/forklift-detection
ExecStart=/opt/forklift-detection/bin/python app/main.py
Restart=always
RestartSec=10
Environment="PYTHONUNBUFFERED=1"
Environment="CUDA_VISIBLE_DEVICES=0"

[Install]
WantedBy=multi-user.target
```

```bash
# 启动服务
sudo systemctl daemon-reload
sudo systemctl enable forklift-detection
sudo systemctl start forklift-detection

# 查看状态
sudo systemctl status forklift-detection
```

## 4. 配置文件

### 4.1 设备配置 (config/device.yaml)
```yaml
device:
  id: "edge-001"
  name: "Warehouse A - Zone 1"
  location:
    latitude: 31.2304
    longitude: 121.4737
  hardware:
    model: "Jetson Xavier NX"
    memory: "8GB"
    storage: "512GB"

cloud:
  api_url: "https://api.forklift-detection.com"
  api_key: "${CLOUD_API_KEY}"
  mqtt_broker: "mqtt.forklift-detection.com"
  mqtt_port: 8883
  mqtt_username: "edge-001"
  mqtt_password: "${MQTT_PASSWORD}"

network:
  primary: "eth0"
  backup: "wwan0"
  health_check_interval: 30
  health_check_url: "https://api.forklift-detection.com/health"
```

### 4.2 摄像头配置 (config/cameras.yaml)
```yaml
cameras:
  - id: "cam-001"
    name: "Main Entrance"
    rtsp_url: "rtsp://admin:password@192.168.1.101:554/stream1"
    resolution: "1920x1080"
    fps: 30
    enabled: true
    roi:
      - x: 0
        y: 400
        width: 1920
        height: 680

  - id: "cam-002"
    name: "Loading Dock"
    rtsp_url: "rtsp://admin:password@192.168.1.102:554/stream1"
    resolution: "1920x1080"
    fps: 30
    enabled: true

  - id: "cam-003"
    name: "Storage Area"
    rtsp_url: "rtsp://admin:password@192.168.1.103:554/stream1"
    resolution: "1920x1080"
    fps: 25
    enabled: false
```

### 4.3 推理配置 (config/inference.yaml)
```yaml
model:
  path: "/app/models/yolov8n_int8.trt"
  input_size: [640, 640]
  confidence_threshold: 0.5
  nms_threshold: 0.45
  max_detections: 100

classes:
  - id: 0
    name: "forklift"
    color: [255, 0, 0]
  - id: 1
    name: "person"
    color: [0, 255, 0]
  - id: 2
    name: "obstacle"
    color: [0, 0, 255]

inference:
  batch_size: 1
  num_streams: 2
  async_mode: true
  warmup_iterations: 10

collision_detection:
  distance_threshold: 2.0  # meters
  time_threshold: 3.0      # seconds
  alert_cooldown: 10.0     # seconds
```

## 5. 监控与维护

### 5.1 系统监控
```bash
# 安装监控工具
sudo apt install htop iotop iftop -y

# GPU监控
watch -n 1 tegrastats

# 或使用jtop (推荐)
sudo pip install jetson-stats
sudo jtop
```

### 5.2 日志管理
```bash
# 配置logrotate
sudo nano /etc/logrotate.d/forklift-detection
```

```
/opt/forklift-detection/logs/*.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
    create 0644 jetson jetson
}
```

### 5.3 健康检查脚本
```bash
#!/bin/bash
# /opt/forklift-detection/scripts/health-check.sh

# 检查服务状态
if ! systemctl is-active --quiet forklift-detection; then
    echo "Service is down, restarting..."
    sudo systemctl restart forklift-detection
fi

# 检查磁盘空间
DISK_USAGE=$(df /opt/forklift-detection/cache | tail -1 | awk '{print $5}' | sed 's/%//')
if [ $DISK_USAGE -gt 80 ]; then
    echo "Disk usage high: ${DISK_USAGE}%"
    # 清理旧缓存
    find /opt/forklift-detection/cache/videos -mtime +7 -delete
fi

# 检查内存
MEM_USAGE=$(free | grep Mem | awk '{print int($3/$2 * 100)}')
if [ $MEM_USAGE -gt 90 ]; then
    echo "Memory usage high: ${MEM_USAGE}%"
    # 重启服务释放内存
    sudo systemctl restart forklift-detection
fi
```

```bash
# 添加到crontab
crontab -e
# */5 * * * * /opt/forklift-detection/scripts/health-check.sh >> /opt/forklift-detection/logs/health-check.log 2>&1
```

## 6. 故障排查

### 6.1 常见问题

#### 推理速度慢
```bash
# 检查GPU使用率
tegrastats

# 检查是否使用了TensorRT
grep "TensorRT" /opt/forklift-detection/logs/app.log

# 确认性能模式
sudo nvpmodel -q
```

#### 网络连接问题
```bash
# 测试云端连接
curl -I https://api.forklift-detection.com/health

# 测试MQTT连接
mosquitto_sub -h mqtt.forklift-detection.com -t test -u edge-001 -P password

# 检查网络接口
ip addr show
```

#### 摄像头无法连接
```bash
# 测试RTSP流
ffplay rtsp://admin:password@192.168.1.101:554/stream1

# 检查网络连通性
ping 192.168.1.101

# 查看应用日志
tail -f /opt/forklift-detection/logs/app.log | grep "camera"
```

### 6.2 性能调优

#### 降低功耗
```bash
# 使用节能模式 (Jetson Xavier NX)
sudo nvpmodel -m 2  # 10W模式

# 降低推理频率
# 修改config/inference.yaml: fps: 15
```

#### 提升性能
```bash
# 最大性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 增加swap (如果内存不足)
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

## 7. 安全加固

### 7.1 系统安全
```bash
# 修改默认密码
passwd

# 禁用root登录
sudo nano /etc/ssh/sshd_config
# PermitRootLogin no

# 配置防火墙
sudo ufw enable
sudo ufw allow 22/tcp
sudo ufw allow 1883/tcp
sudo ufw allow 8883/tcp
```

### 7.2 应用安全
```bash
# 使用环境变量存储敏感信息
export CLOUD_API_KEY="your-api-key"
export MQTT_PASSWORD="your-mqtt-password"

# 或使用.env文件
nano /opt/forklift-detection/.env
```

```
CLOUD_API_KEY=your-api-key
MQTT_PASSWORD=your-mqtt-password
```

```bash
# 限制文件权限
chmod 600 /opt/forklift-detection/.env
```

## 8. 批量部署

### 8.1 镜像克隆
```bash
# 在配置好的设备上创建镜像
sudo dd if=/dev/mmcblk0 of=/mnt/usb/jetson-image.img bs=4M status=progress

# 压缩镜像
gzip /mnt/usb/jetson-image.img

# 在新设备上恢复
sudo dd if=/mnt/usb/jetson-image.img.gz of=/dev/mmcblk0 bs=4M status=progress
```

### 8.2 自动化配置脚本
```bash
#!/bin/bash
# setup-device.sh

DEVICE_ID=$1
DEVICE_NAME=$2

# 更新设备ID
sed -i "s/edge-001/${DEVICE_ID}/g" /opt/forklift-detection/config/device.yaml

# 更新主机名
sudo hostnamectl set-hostname ${DEVICE_ID}

# 重启服务
sudo systemctl restart forklift-detection

echo "Device ${DEVICE_ID} configured successfully"
```

## 9. 更新与升级

参见 `ota-update.md` 文档。

## 10. 技术支持

- **文档**: https://docs.forklift-detection.com
- **问题反馈**: support@forklift-detection.com
- **社区论坛**: https://forum.forklift-detection.com
