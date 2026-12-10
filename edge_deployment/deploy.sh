#!/bin/bash
# Jetson边缘设备部署脚本

set -e

echo "=========================================="
echo "Jetson Edge Deployment Script"
echo "=========================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 配置变量
INSTALL_DIR="/opt/forklift-detection"
MODEL_DIR="${INSTALL_DIR}/models"
CONFIG_DIR="${INSTALL_DIR}/config"
LOG_DIR="${INSTALL_DIR}/logs"
CACHE_DIR="${INSTALL_DIR}/cache"

# 检查是否在Jetson设备上运行
check_jetson() {
    echo -e "${YELLOW}Checking if running on Jetson device...${NC}"
    if [ ! -f /etc/nv_tegra_release ]; then
        echo -e "${RED}Error: Not running on Jetson device${NC}"
        echo "This script is designed for NVIDIA Jetson devices"
        exit 1
    fi

    echo -e "${GREEN}✓ Jetson device detected${NC}"
    cat /etc/nv_tegra_release
}

# 检查CUDA和TensorRT
check_dependencies() {
    echo -e "\n${YELLOW}Checking dependencies...${NC}"

    # 检查CUDA
    if ! command -v nvcc &> /dev/null; then
        echo -e "${RED}Error: CUDA not found${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ CUDA found: $(nvcc --version | grep release)${NC}"

    # 检查Python
    if ! command -v python3 &> /dev/null; then
        echo -e "${RED}Error: Python3 not found${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Python3 found: $(python3 --version)${NC}"

    # 检查Docker
    if ! command -v docker &> /dev/null; then
        echo -e "${YELLOW}Warning: Docker not found. Installing Docker...${NC}"
        install_docker
    else
        echo -e "${GREEN}✓ Docker found: $(docker --version)${NC}"
    fi
}

# 安装Docker
install_docker() {
    echo -e "${YELLOW}Installing Docker...${NC}"
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    sudo usermod -aG docker $USER
    rm get-docker.sh
    echo -e "${GREEN}✓ Docker installed${NC}"
    echo -e "${YELLOW}Please log out and log back in for Docker permissions to take effect${NC}"
}

# 创建目录结构
create_directories() {
    echo -e "\n${YELLOW}Creating directory structure...${NC}"
    sudo mkdir -p ${INSTALL_DIR}
    sudo mkdir -p ${MODEL_DIR}
    sudo mkdir -p ${CONFIG_DIR}
    sudo mkdir -p ${LOG_DIR}
    sudo mkdir -p ${CACHE_DIR}/video
    sudo mkdir -p ${CACHE_DIR}/metadata

    sudo chown -R $USER:$USER ${INSTALL_DIR}
    echo -e "${GREEN}✓ Directories created${NC}"
}

# 安装Python依赖
install_python_deps() {
    echo -e "\n${YELLOW}Installing Python dependencies...${NC}"

    # 升级pip
    python3 -m pip install --upgrade pip

    # 安装依赖
    if [ -f "requirements.txt" ]; then
        pip3 install -r requirements.txt
        echo -e "${GREEN}✓ Python dependencies installed${NC}"
    else
        echo -e "${YELLOW}Warning: requirements.txt not found${NC}"
    fi
}

# 构建Docker镜像
build_docker_image() {
    echo -e "\n${YELLOW}Building Docker image...${NC}"

    if [ ! -f "Dockerfile.jetson" ]; then
        echo -e "${RED}Error: Dockerfile.jetson not found${NC}"
        exit 1
    fi

    docker build -f Dockerfile.jetson -t forklift-detection:jetson .
    echo -e "${GREEN}✓ Docker image built${NC}"
}

# 转换模型为TensorRT
convert_model() {
    echo -e "\n${YELLOW}Converting model to TensorRT...${NC}"

    read -p "Enter path to ONNX model (or press Enter to skip): " ONNX_PATH

    if [ -z "$ONNX_PATH" ]; then
        echo -e "${YELLOW}Skipping model conversion${NC}"
        return
    fi

    if [ ! -f "$ONNX_PATH" ]; then
        echo -e "${RED}Error: ONNX model not found: $ONNX_PATH${NC}"
        return
    fi

    read -p "Select precision (fp16/int8) [fp16]: " PRECISION
    PRECISION=${PRECISION:-fp16}

    ENGINE_PATH="${MODEL_DIR}/model_${PRECISION}.engine"

    python3 tensorrt_convert.py \
        --onnx "$ONNX_PATH" \
        --output "$ENGINE_PATH" \
        --precision "$PRECISION" \
        --batch-size 1 \
        --workspace 2 \
        --verify

    echo -e "${GREEN}✓ Model converted to TensorRT${NC}"
    echo -e "Engine saved to: ${ENGINE_PATH}"
}

# 配置环境变量
setup_environment() {
    echo -e "\n${YELLOW}Setting up environment...${NC}"

    # 创建.env文件
    cat > ${INSTALL_DIR}/.env << EOF
# 云端API配置
CLOUD_API_URL=https://api.example.com
CLOUD_API_KEY=your_api_key_here

# MQTT配置
MQTT_BROKER=mqtt.example.com
MQTT_PORT=8883
MQTT_USERNAME=device_001
MQTT_PASSWORD=your_password_here

# 设备配置
DEVICE_ID=jetson_001
DEVICE_LOCATION=warehouse_a

# 模型配置
MODEL_PATH=${MODEL_DIR}/model_fp16.engine
CONFIDENCE_THRESHOLD=0.5
NMS_THRESHOLD=0.4

# 缓存配置
CACHE_MAX_SIZE_GB=50
CACHE_RETENTION_DAYS=7

# 日志配置
LOG_LEVEL=INFO
EOF

    echo -e "${GREEN}✓ Environment configured${NC}"
    echo -e "${YELLOW}Please edit ${INSTALL_DIR}/.env to configure your settings${NC}"
}

# 运行基准测试
run_benchmark() {
    echo -e "\n${YELLOW}Running benchmark test...${NC}"

    read -p "Enter path to TensorRT engine: " ENGINE_PATH
    read -p "Enter path to test images directory: " TEST_IMAGES

    if [ ! -f "$ENGINE_PATH" ]; then
        echo -e "${RED}Error: Engine not found: $ENGINE_PATH${NC}"
        return
    fi

    if [ ! -d "$TEST_IMAGES" ]; then
        echo -e "${RED}Error: Test images directory not found: $TEST_IMAGES${NC}"
        return
    fi

    python3 benchmark.py \
        --engine "$ENGINE_PATH" \
        --images "$TEST_IMAGES" \
        --warmup 10 \
        --runs 100 \
        --output "${LOG_DIR}/benchmark_results.json"

    echo -e "${GREEN}✓ Benchmark completed${NC}"
}

# 启动服务
start_service() {
    echo -e "\n${YELLOW}Starting edge detection service...${NC}"

    # 使用Docker运行
    docker run -d \
        --name forklift-detection \
        --restart unless-stopped \
        --runtime nvidia \
        --network host \
        -v ${MODEL_DIR}:/opt/forklift-detection/models \
        -v ${CONFIG_DIR}:/opt/forklift-detection/config \
        -v ${LOG_DIR}:/opt/forklift-detection/logs \
        -v ${CACHE_DIR}:/opt/forklift-detection/cache \
        --env-file ${INSTALL_DIR}/.env \
        forklift-detection:jetson

    echo -e "${GREEN}✓ Service started${NC}"
    echo -e "Use 'docker logs -f forklift-detection' to view logs"
}

# 主菜单
show_menu() {
    echo -e "\n${GREEN}=========================================="
    echo "Jetson Edge Deployment Menu"
    echo "==========================================${NC}"
    echo "1. Full installation (recommended for first time)"
    echo "2. Check dependencies"
    echo "3. Build Docker image"
    echo "4. Convert model to TensorRT"
    echo "5. Run benchmark test"
    echo "6. Start service"
    echo "7. Stop service"
    echo "8. View logs"
    echo "9. Exit"
    echo ""
    read -p "Select option [1-9]: " option

    case $option in
        1)
            check_jetson
            check_dependencies
            create_directories
            install_python_deps
            build_docker_image
            setup_environment
            echo -e "\n${GREEN}Installation completed!${NC}"
            echo -e "Next steps:"
            echo -e "1. Edit ${INSTALL_DIR}/.env with your configuration"
            echo -e "2. Convert your model using option 4"
            echo -e "3. Start the service using option 6"
            ;;
        2)
            check_jetson
            check_dependencies
            ;;
        3)
            build_docker_image
            ;;
        4)
            convert_model
            ;;
        5)
            run_benchmark
            ;;
        6)
            start_service
            ;;
        7)
            docker stop forklift-detection
            docker rm forklift-detection
            echo -e "${GREEN}✓ Service stopped${NC}"
            ;;
        8)
            docker logs -f forklift-detection
            ;;
        9)
            echo "Exiting..."
            exit 0
            ;;
        *)
            echo -e "${RED}Invalid option${NC}"
            ;;
    esac

    show_menu
}

# 主程序
main() {
    # 检查是否以root运行
    if [ "$EUID" -eq 0 ]; then
        echo -e "${RED}Please do not run this script as root${NC}"
        exit 1
    fi

    show_menu
}

main
