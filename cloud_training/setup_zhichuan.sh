#!/bin/bash
# 智川云环境配置脚本
# 适用于 PyTorch 2.0 + CUDA 11.8 镜像

set -e

echo "=========================================="
echo "智川云 YOLOv8 训练环境配置"
echo "=========================================="

# 验证CUDA环境
echo "[1/7] 验证CUDA环境..."

# 优先使用PyTorch检测CUDA（更可靠）
if python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    CUDA_VERSION=$(python -c "import torch; print(torch.version.cuda)" 2>/dev/null)
    echo "✅ 检测到CUDA版本: $CUDA_VERSION (通过PyTorch)"

    # 检查是否为11.8
    if [[ "$CUDA_VERSION" == "11.8" ]]; then
        echo "✅ CUDA版本匹配"
    else
        echo "⚠️  警告: CUDA版本为 $CUDA_VERSION (期望 11.8)"
        echo "   但PyTorch已正确配置CUDA，可以继续"
    fi
elif command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
    echo "✅ 检测到CUDA版本: $CUDA_VERSION (通过nvcc)"
else
    echo "❌ 错误: 未检测到CUDA"
    echo "请确保使用包含CUDA的镜像"
    exit 1
fi

# 检查GPU
if command -v nvidia-smi &> /dev/null; then
    echo "GPU信息:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "⚠️  警告: nvidia-smi不可用"
fi
echo ""

# 更新系统包
echo "[2/7] 更新系统包..."
apt-get update -qq

# 安装系统依赖
echo "[3/7] 安装系统依赖..."
apt-get install -y -qq \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    git \
    wget \
    vim \
    htop \
    tmux

# 升级pip
echo "[4/7] 升级pip..."
python -m pip install --upgrade pip -q

# 安装Python依赖
echo "[5/7] 安装训练依赖..."
python -m pip install -q \
    ultralytics==8.0.196 \
    torch==2.0.1 \
    torchvision==0.15.2 \
    tensorboard==2.14.0 \
    pandas==2.0.3 \
    matplotlib==3.7.2 \
    seaborn==0.12.2 \
    pyyaml==6.0.1 \
    tqdm==4.66.1 \
    opencv-python==4.8.0.76 \
    pillow==10.0.0 \
    psutil==5.9.5 \
    nvidia-ml-py3==7.352.0

# 配置Jupyter（如果需要）
echo "[6/7] 配置Jupyter..."
python -m pip install -q jupyter jupyterlab
jupyter notebook --generate-config
echo "c.NotebookApp.ip = '0.0.0.0'" >> ~/.jupyter/jupyter_notebook_config.py
echo "c.NotebookApp.open_browser = False" >> ~/.jupyter/jupyter_notebook_config.py
echo "c.NotebookApp.port = 8888" >> ~/.jupyter/jupyter_notebook_config.py

# 创建工作目录
echo "[7/7] 创建工作目录..."
mkdir -p ~/forklift-training/{data,runs,weights,logs}

# 下载预训练权重
echo "下载YOLOv8n预训练权重..."
cd ~/forklift-training/weights
wget -q https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# 验证GPU
echo ""
echo "=========================================="
echo "环境配置完成！"
echo "=========================================="
echo ""
python3 << EOF
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    print(f"GPU名称: {torch.cuda.get_device_name(0)}")
    print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
EOF

echo ""
echo "下一步："
echo "1. 上传数据集到 ~/forklift-training/data/"
echo "2. 运行训练: python train.py"
echo "3. 监控训练: tensorboard --logdir=runs --host=0.0.0.0 --port=6006"
echo ""
