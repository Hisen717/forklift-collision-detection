#!/bin/bash
# 边缘设备卸载脚本

set -e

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

if [ "$EUID" -ne 0 ]; then
    echo_error "Please run as root (use sudo)"
    exit 1
fi

INSTALL_DIR="/opt/forklift-detection"

echo_warn "This will completely remove the forklift detection system"
read -p "Are you sure? (yes/no) " -r
if [[ ! $REPLY == "yes" ]]; then
    echo_info "Uninstall cancelled"
    exit 0
fi

# 停止服务
echo_info "Stopping service..."
systemctl stop forklift-detection || true
systemctl disable forklift-detection || true

# 删除systemd服务
echo_info "Removing systemd service..."
rm -f /etc/systemd/system/forklift-detection.service
systemctl daemon-reload

# 删除cron任务
echo_info "Removing cron jobs..."
crontab -l | grep -v "forklift-detection" | crontab - || true

# 删除logrotate配置
echo_info "Removing logrotate config..."
rm -f /etc/logrotate.d/forklift-detection

# 删除安装目录
echo_info "Removing installation directory..."
rm -rf $INSTALL_DIR

echo_info "Uninstall completed successfully!"
