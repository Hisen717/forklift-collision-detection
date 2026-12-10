# Jetson设备设置指南

## 快速开始

本指南帮助您快速设置NVIDIA Jetson设备用于叉车碰撞检测系统。

## 设备选型

### 对比表

| 型号 | 价格 | AI性能 | 内存 | 适用场景 | 推荐度 |
|------|------|--------|------|----------|--------|
| **Jetson Xavier NX** | ¥2,500-3,000 | 21 TOPS | 8GB | 1-2路摄像头，实时检测 | ⭐⭐⭐⭐⭐ |
| Jetson Nano | ¥1,000-1,500 | 0.5 TFLOPS | 4GB | 单路摄像头，低帧率 | ⭐⭐⭐ |
| Jetson AGX Orin | ¥5,000+ | 275 TOPS | 32/64GB | 多路摄像头，高性能 | ⭐⭐⭐⭐ |

### 推荐配置: Jetson Xavier NX

**为什么选择Xavier NX?**
- ✅ 性价比最优
- ✅ 性能充足 (30+ FPS @ 1080p)
- ✅ 功耗适中 (10-20W)
- ✅ 支持双路摄像头
- ✅ 8GB内存足够运行完整系统

## 购买清单

### 必需品

1. **Jetson Xavier NX 开发套件**
   - 价格: ¥2,500 - ¥3,000
   - 包含: 主板 + 散热器 + 电源适配器
   - 购买渠道: 淘宝、京东、NVIDIA官方

2. **存储卡**
   - microSD卡: 128GB Class 10 UHS-I
   - 价格: ¥100 - ¥150
   - 推荐品牌: SanDisk Extreme

3. **摄像头** (选一)
   - USB摄像头: 罗技C920 (¥500-700)
   - CSI摄像头: IMX219 (¥150-250)
   - IP摄像头: 海康威视 (¥300-800)

### 可选配件

1. **NVMe SSD** (推荐)
   - 容量: 256GB+
   - 价格: ¥300 - ¥500
   - 优势: 更快的读写速度，更可靠

2. **WiFi模块**
   - Intel 8265NGW (¥80-120)
   - 支持双频WiFi + 蓝牙

3. **外壳**
   - 金属外壳 + 风扇 (¥150-250)
   - 提供更好的散热

**总预算**: ¥3,000 - ¥4,500

## 初始设置

### 1. 刷写系统

#### 方法A: 使用SDK Manager (推荐)

**准备工作**:
- Ubuntu 18.04/20.04主机 (或虚拟机)
- USB Type-C数据线
- 稳定的网络连接

**步骤**:

1. 在主机上下载SDK Manager
```bash
# 访问 https://developer.nvidia.com/nvidia-sdk-manager
# 下载并安装SDK Manager

sudo apt install ./sdkmanager_[version].deb
```

2. 启动SDK Manager
```bash
sdkmanager
```

3. 登录NVIDIA账号

4. 选择设备
   - Target Hardware: Jetson Xavier NX
   - JetPack Version: 5.1.2 (推荐)

5. 连接Jetson
   - 使用USB-C线连接Jetson到主机
   - 按住Recovery按钮，接通电源
   - 松开Recovery按钮

6. 开始刷写
   - 点击"Flash"开始刷写
   - 等待20-30分钟

7. 完成设置
   - 按照屏幕提示完成初始配置
   - 设置用户名和密码

#### 方法B: 使用SD卡镜像 (快速)

1. 下载镜像
```bash
# 访问 https://developer.nvidia.com/embedded/downloads
# 下载 JetPack 5.1.2 SD Card Image
```

2. 刷写到SD卡
```bash
# 使用Etcher或dd命令
sudo dd if=jetpack-image.img of=/dev/sdX bs=4M status=progress
```

3. 插入SD卡，启动Jetson

### 2. 首次启动配置

```bash
# 连接显示器、键盘、鼠标
# 或通过串口/SSH连接

# 完成初始设置向导
# - 选择语言: English
# - 设置时区: Asia/Shanghai
# - 创建用户: jetson
# - 设置密码
```

### 3. 网络配置

#### 有线网络 (推荐)
```bash
# 插入网线，自动获取IP
# 查看IP地址
ip addr show eth0
```

#### WiFi配置
```bash
# 扫描WiFi
nmcli device wifi list

# 连接WiFi
nmcli device wifi connect "SSID" password "PASSWORD"
```

#### 设置静态IP (可选)
```bash
sudo nano /etc/netplan/01-network-manager-all.yaml

# 添加:
network:
  version: 2
  ethernets:
    eth0:
      dhcp4: no
      addresses: [192.168.1.100/24]
      gateway4: 192.168.1.1
      nameservers:
        addresses: [8.8.8.8, 8.8.4.4]

# 应用配置
sudo netplan apply
```

### 4. 系统更新

```bash
# 更新软件源
sudo apt update

# 升级系统
sudo apt upgrade -y

# 安装基础工具
sudo apt install -y \
    git \
    wget \
    curl \
    nano \
    vim \
    htop \
    iotop \
    net-tools \
    python3-pip \
    build-essential
```

### 5. 性能模式设置

```bash
# 查看可用的性能模式
sudo nvpmodel -q

# 设置为最大性能模式 (MODE 0)
sudo nvpmodel -m 0

# 锁定最大时钟频率
sudo jetson_clocks

# 查看当前状态
sudo tegrastats
```

**性能模式说明**:
- MODE 0 (MAXN): 最大性能，功耗15-20W
- MODE 1 (15W): 平衡模式
- MODE 2 (10W): 节能模式

### 6. 存储配置

#### 使用NVMe SSD (推荐)

```bash
# 检测NVMe设备
lsblk

# 格式化NVMe
sudo mkfs.ext4 /dev/nvme0n1

# 挂载
sudo mkdir /mnt/nvme
sudo mount /dev/nvme0n1 /mnt/nvme

# 自动挂载
echo '/dev/nvme0n1 /mnt/nvme ext4 defaults 0 2' | sudo tee -a /etc/fstab

# 将工作目录移到NVMe
sudo mkdir /mnt/nvme/forklift-detection
sudo ln -s /mnt/nvme/forklift-detection /opt/forklift-detection
```

#### 扩展Swap空间

```bash
# 创建4GB swap文件
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 永久启用
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# 验证
free -h
```

### 7. Docker安装

```bash
# 安装Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# 添加用户到docker组
sudo usermod -aG docker $USER

# 安装NVIDIA Container Runtime
sudo apt install nvidia-docker2

# 重启Docker
sudo systemctl restart docker

# 测试
docker run --rm --runtime nvidia nvidia/cuda:11.4.0-base nvidia-smi
```

### 8. 摄像头测试

#### USB摄像头
```bash
# 列出设备
ls /dev/video*

# 查看设备信息
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext

# 测试采集
gst-launch-1.0 v4l2src device=/dev/video0 ! videoconvert ! autovideosink
```

#### CSI摄像头
```bash
# 测试CSI摄像头
gst-launch-1.0 nvarguscamerasrc ! 'video/x-raw(memory:NVMM),width=1920,height=1080,framerate=30/1' ! nvoverlaysink
```

#### RTSP流
```bash
# 测试RTSP流
gst-launch-1.0 rtspsrc location=rtsp://192.168.1.100:554/stream ! decodebin ! autovideosink
```

## 远程访问设置

### SSH配置

```bash
# 启用SSH
sudo systemctl enable ssh
sudo systemctl start ssh

# 从远程主机连接
ssh jetson@<jetson-ip>

# 配置SSH密钥 (可选)
ssh-copy-id jetson@<jetson-ip>
```

### VNC配置 (图形界面)

```bash
# 安装VNC服务器
sudo apt install vino

# 配置VNC
gsettings set org.gnome.Vino require-encryption false
gsettings set org.gnome.Vino prompt-enabled false

# 启动VNC
/usr/lib/vino/vino-server &

# 从远程连接
# 使用VNC客户端连接到 <jetson-ip>:5900
```

### VS Code远程开发

```bash
# 在本地VS Code安装Remote-SSH扩展
# 连接到 jetson@<jetson-ip>
# 即可远程开发和调试
```

## 系统监控

### 实时监控工具

```bash
# GPU和系统状态
sudo tegrastats

# GPU详细信息
watch -n 1 nvidia-smi

# CPU和内存
htop

# 磁盘IO
iotop

# 网络流量
iftop
```

### 温度监控

```bash
# 查看温度
cat /sys/devices/virtual/thermal/thermal_zone*/temp

# 持续监控
watch -n 1 'cat /sys/devices/virtual/thermal/thermal_zone*/temp'
```

### 功耗监控

```bash
# 查看功耗
sudo tegrastats | grep POM

# 或使用jtop
sudo pip3 install jetson-stats
sudo jtop
```

## 常见问题

### Q1: 无法启动，红灯常亮
**A**: 检查电源适配器，确保使用5V/4A电源

### Q2: 系统卡顿
**A**:
```bash
# 检查性能模式
sudo nvpmodel -q

# 设置最大性能
sudo nvpmodel -m 0
sudo jetson_clocks
```

### Q3: 存储空间不足
**A**:
```bash
# 清理apt缓存
sudo apt clean
sudo apt autoclean

# 清理Docker
docker system prune -a

# 使用NVMe SSD
```

### Q4: 摄像头无法识别
**A**:
```bash
# 检查USB设备
lsusb

# 检查video设备
ls -l /dev/video*

# 重新插拔摄像头
```

### Q5: 网络连接不稳定
**A**:
```bash
# 使用有线网络
# 或更新WiFi驱动

# 检查网络状态
nmcli device status
```

## 性能优化建议

### 1. 使用NVMe SSD
- 提升IO性能10倍以上
- 减少SD卡损坏风险

### 2. 启用最大性能模式
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 3. 优化散热
- 使用主动散热风扇
- 保持良好通风
- 避免阳光直射

### 4. 定期维护
```bash
# 每周清理缓存
sudo apt clean
docker system prune

# 每月更新系统
sudo apt update && sudo apt upgrade
```

## 下一步

完成Jetson设置后，请参考:
- [边缘部署指南](EDGE_DEPLOYMENT_GUIDE.md) - 部署检测系统
- [设备选型建议](DEVICE_SELECTION.md) - 详细的设备对比

## 参考资源

- [Jetson Xavier NX官方文档](https://developer.nvidia.com/embedded/jetson-xavier-nx)
- [JetPack SDK文档](https://docs.nvidia.com/jetson/jetpack/)
- [Jetson社区论坛](https://forums.developer.nvidia.com/c/agx-autonomous-machines/jetson-embedded-systems/)
