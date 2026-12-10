#!/bin/bash
# 智川云快速启动脚本

set -e

echo "=========================================="
echo "智川云 YOLOv8 训练 - 快速启动"
echo "=========================================="
echo ""

# 检查环境
echo "[1/4] 检查环境..."
if ! command -v python3 &> /dev/null; then
    echo "错误: Python3未安装"
    exit 1
fi

if ! python3 -c "import torch" &> /dev/null; then
    echo "错误: PyTorch未安装，请先运行 setup_zhichuan.sh"
    exit 1
fi

echo "✅ 环境检查通过"
echo ""

# 检查数据集
echo "[2/4] 检查数据集..."
if [ ! -f "configs/forklift.yaml" ]; then
    echo "错误: 数据集配置文件不存在: configs/forklift.yaml"
    exit 1
fi

echo "✅ 数据集配置存在"
echo ""

# 检查预训练权重
echo "[3/4] 检查预训练权重..."
if [ ! -f "yolov8n.pt" ]; then
    echo "下载YOLOv8n预训练权重..."
    wget -q https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
    echo "✅ 权重下载完成"
else
    echo "✅ 权重已存在"
fi
echo ""

# 开始训练
echo "[4/4] 启动训练..."
echo ""
echo "训练配置:"
echo "  模型: YOLOv8n"
echo "  轮数: 150"
echo "  批次: 16"
echo "  图像: 640x640"
echo "  混合精度: 是"
echo "  早停: 50轮"
echo "  成本限制: ¥500"
echo ""
read -p "按Enter开始训练，或Ctrl+C取消..."
echo ""

# 使用tmux运行训练（推荐）
if command -v tmux &> /dev/null; then
    echo "使用tmux会话运行训练..."
    tmux new-session -d -s yolov8_training "python3 train.py \
        --data configs/forklift.yaml \
        --model yolov8n.pt \
        --epochs 150 \
        --batch 16 \
        --imgsz 640 \
        --patience 50 \
        --cost-per-hour 0.99 \
        --max-cost 500 \
        --project runs/train \
        --name forklift_yolov8n"

    echo ""
    echo "✅ 训练已在tmux会话中启动"
    echo ""
    echo "查看训练进度:"
    echo "  tmux attach -t yolov8_training"
    echo ""
    echo "分离会话: Ctrl+B, 然后按D"
    echo "重新连接: tmux attach -t yolov8_training"
    echo ""
else
    echo "tmux未安装，直接运行训练..."
    python3 train.py \
        --data configs/forklift.yaml \
        --model yolov8n.pt \
        --epochs 150 \
        --batch 16 \
        --imgsz 640 \
        --patience 50 \
        --cost-per-hour 0.99 \
        --max-cost 500 \
        --project runs/train \
        --name forklift_yolov8n
fi

echo ""
echo "=========================================="
echo "训练启动完成！"
echo "=========================================="
