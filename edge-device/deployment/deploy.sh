#!/bin/bash
# 边缘设备一键部署脚本

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

echo_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

echo_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查是否为root
if [ "$EUID" -ne 0 ]; then
    echo_error "Please run as root (use sudo)"
    exit 1
fi

# 检查是否为Jetson设备
if [ ! -f /etc/nv_tegra_release ]; then
    echo_warn "This script is optimized for NVIDIA Jetson devices"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 配置参数
DEVICE_ID=${1:-"edge-001"}
INSTALL_DIR="/opt/forklift-detection"
REPO_URL="https://github.com/your-org/forklift-detection.git"
BRANCH="main"

echo_info "Starting deployment for device: $DEVICE_ID"

# 1. 系统更新
echo_info "Updating system packages..."
apt update && apt upgrade -y

# 2. 安装依赖
echo_info "Installing dependencies..."
apt install -y \
    python3.8 \
    python3-pip \
    python3-venv \
    git \
    docker.io \
    docker-compose \
    redis-server \
    mosquitto \
    mosquitto-clients \
    ffmpeg \
    htop \
    iotop \
    iftop

# 3. 配置Docker
echo_info "Configuring Docker..."
usermod -aG docker $SUDO_USER || true
systemctl enable docker
systemctl start docker

# 4. 设置性能模式 (Jetson)
if [ -f /usr/bin/nvpmodel ]; then
    echo_info "Setting Jetson to maximum performance mode..."
    nvpmodel -m 0
    jetson_clocks
fi

# 5. 创建安装目录
echo_info "Creating installation directory..."
mkdir -p $INSTALL_DIR/{models,cache/{videos,metadata},logs,config}

# 6. 克隆代码
if [ -d "$INSTALL_DIR/app" ]; then
    echo_info "Updating existing installation..."
    cd $INSTALL_DIR/app
    git pull
else
    echo_info "Cloning repository..."
    git clone -b $BRANCH $REPO_URL $INSTALL_DIR/app
fi

# 7. 创建Python虚拟环境
echo_info "Creating Python virtual environment..."
python3 -m venv $INSTALL_DIR/venv
source $INSTALL_DIR/venv/bin/activate

# 8. 安装Python依赖
echo_info "Installing Python packages..."
pip install --upgrade pip
pip install -r $INSTALL_DIR/app/edge-device/requirements.txt

# 9. 下载模型文件
echo_info "Downloading AI models..."
MODEL_URL="https://your-cdn.com/models/yolov8n_int8.trt"
wget -O $INSTALL_DIR/models/yolov8n_int8.trt $MODEL_URL || echo_warn "Model download failed, please download manually"

# 10. 生成配置文件
echo_info "Generating configuration files..."

cat > $INSTALL_DIR/config/device.yaml <<EOF
device:
  id: "$DEVICE_ID"
  name: "Edge Device $DEVICE_ID"
  location:
    latitude: 0.0
    longitude: 0.0
  hardware:
    model: "$(cat /proc/device-tree/model 2>/dev/null || echo 'Unknown')"
    memory: "$(free -h | awk '/^Mem:/ {print $2}')"
    storage: "$(df -h / | awk 'NR==2 {print $2}')"

cloud:
  api_url: "https://api.forklift-detection.com"
  api_key: "\${CLOUD_API_KEY}"
  mqtt_broker: "mqtt.forklift-detection.com"
  mqtt_port: 8883
  mqtt_username: "$DEVICE_ID"
  mqtt_password: "\${MQTT_PASSWORD}"

network:
  primary: "eth0"
  backup: "wwan0"
  health_check_interval: 30
  health_check_url: "https://api.forklift-detection.com/health"

cache:
  max_size_gb: 100
  retention_days: 7
  video_dir: "$INSTALL_DIR/cache/videos"
  metadata_dir: "$INSTALL_DIR/cache/metadata"
EOF

cat > $INSTALL_DIR/config/cameras.yaml <<EOF
cameras:
  - id: "cam-001"
    name: "Camera 1"
    rtsp_url: "rtsp://admin:password@192.168.1.101:554/stream1"
    resolution: "1920x1080"
    fps: 30
    enabled: true
EOF

cat > $INSTALL_DIR/config/inference.yaml <<EOF
model:
  path: "$INSTALL_DIR/models/yolov8n_int8.trt"
  input_size: [640, 640]
  confidence_threshold: 0.5
  nms_threshold: 0.45

inference:
  batch_size: 1
  num_streams: 2
  async_mode: true

collision_detection:
  distance_threshold: 2.0
  time_threshold: 3.0
  alert_cooldown: 10.0
EOF

# 11. 创建环境变量文件
cat > $INSTALL_DIR/.env <<EOF
DEVICE_ID=$DEVICE_ID
CLOUD_API_KEY=your-api-key-here
MQTT_PASSWORD=your-mqtt-password-here
PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=0
EOF

chmod 600 $INSTALL_DIR/.env

# 12. 创建systemd服务
echo_info "Creating systemd service..."

cat > /etc/systemd/system/forklift-detection.service <<EOF
[Unit]
Description=Forklift Collision Detection Service
After=network.target docker.service

[Service]
Type=simple
User=$SUDO_USER
WorkingDirectory=$INSTALL_DIR
EnvironmentFile=$INSTALL_DIR/.env
ExecStart=$INSTALL_DIR/venv/bin/python $INSTALL_DIR/app/edge-device/main.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# 13. 创建健康检查脚本
cat > $INSTALL_DIR/scripts/health-check.sh <<'EOF'
#!/bin/bash

# 检查服务状态
if ! systemctl is-active --quiet forklift-detection; then
    echo "Service is down, restarting..."
    systemctl restart forklift-detection
fi

# 检查磁盘空间
DISK_USAGE=$(df /opt/forklift-detection/cache | tail -1 | awk '{print $5}' | sed 's/%//')
if [ $DISK_USAGE -gt 80 ]; then
    echo "Disk usage high: ${DISK_USAGE}%"
    find /opt/forklift-detection/cache/videos -mtime +7 -delete
fi

# 检查内存
MEM_USAGE=$(free | grep Mem | awk '{print int($3/$2 * 100)}')
if [ $MEM_USAGE -gt 90 ]; then
    echo "Memory usage high: ${MEM_USAGE}%"
    systemctl restart forklift-detection
fi
EOF

chmod +x $INSTALL_DIR/scripts/health-check.sh

# 14. 添加cron任务
echo_info "Setting up cron jobs..."
(crontab -l 2>/dev/null; echo "*/5 * * * * $INSTALL_DIR/scripts/health-check.sh >> $INSTALL_DIR/logs/health-check.log 2>&1") | crontab -

# 15. 配置logrotate
cat > /etc/logrotate.d/forklift-detection <<EOF
$INSTALL_DIR/logs/*.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
    create 0644 $SUDO_USER $SUDO_USER
}
EOF

# 16. 启动服务
echo_info "Starting service..."
systemctl daemon-reload
systemctl enable forklift-detection
systemctl start forklift-detection

# 17. 显示状态
sleep 3
systemctl status forklift-detection --no-pager

echo_info "Deployment completed successfully!"
echo_info "Device ID: $DEVICE_ID"
echo_info "Installation directory: $INSTALL_DIR"
echo_info ""
echo_info "Next steps:"
echo_info "1. Edit $INSTALL_DIR/.env to set API keys"
echo_info "2. Edit $INSTALL_DIR/config/cameras.yaml to configure cameras"
echo_info "3. Restart service: sudo systemctl restart forklift-detection"
echo_info "4. View logs: sudo journalctl -u forklift-detection -f"
