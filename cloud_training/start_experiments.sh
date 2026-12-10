#!/bin/bash
# 快速启动批量训练实验

set -e

echo "=========================================="
echo "叉车碰撞检测 - 批量训练实验启动脚本"
echo "=========================================="

# 检查Python环境
if ! command -v python &> /dev/null; then
    echo "❌ Python未安装"
    exit 1
fi

# 检查依赖
echo "检查依赖..."
pip list | grep -q ultralytics || pip install ultralytics
pip list | grep -q pandas || pip install pandas
pip list | grep -q pyyaml || pip install pyyaml

# 检查数据集
echo "检查数据集..."
if [ ! -f "configs/forklift.yaml" ]; then
    echo "❌ 数据集配置文件不存在: configs/forklift.yaml"
    exit 1
fi

# 检查GPU
echo "检查GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "⚠️  未检测到NVIDIA GPU"
fi

# 创建输出目录
mkdir -p experiments

# 询问运行模式
echo ""
echo "请选择运行模式:"
echo "1) 运行全部10个实验 (预计26小时, ¥26)"
echo "2) 运行快速实验 (4个实验, 预计8小时, ¥8)"
echo "3) 运行关键实验 (6个实验, 预计15小时, ¥15)"
echo "4) 自定义选择"
read -p "请输入选项 (1-4): " mode

case $mode in
    1)
        echo "将运行全部10个实验..."
        python run_experiments.py --data configs/forklift.yaml --output experiments
        ;;
    2)
        echo "将运行快速实验 (YOLOv8n变体)..."
        python run_experiments.py \
            --data configs/forklift.yaml \
            --output experiments \
            --experiments \
                exp01_yolov8n_baseline \
                exp03_focal_loss \
                exp04_heavy_augmentation \
                exp08_lower_conf_threshold
        ;;
    3)
        echo "将运行关键实验 (召回率优化)..."
        python run_experiments.py \
            --data configs/forklift.yaml \
            --output experiments \
            --experiments \
                exp01_yolov8n_baseline \
                exp03_focal_loss \
                exp04_heavy_augmentation \
                exp07_high_resolution \
                exp08_lower_conf_threshold \
                exp10_long_training
        ;;
    4)
        echo "可用实验:"
        echo "  exp01_yolov8n_baseline"
        echo "  exp02_yolov8s_larger"
        echo "  exp03_focal_loss"
        echo "  exp04_heavy_augmentation"
        echo "  exp05_multiscale"
        echo "  exp06_sgd_optimizer"
        echo "  exp07_high_resolution"
        echo "  exp08_lower_conf_threshold"
        echo "  exp09_yolov8m_medium"
        echo "  exp10_long_training"
        read -p "请输入实验ID (空格分隔): " experiments
        python run_experiments.py \
            --data configs/forklift.yaml \
            --output experiments \
            --experiments $experiments
        ;;
    *)
        echo "❌ 无效选项"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
echo "查看结果:"
echo "  cat experiments/EXPERIMENT_REPORT.md"
echo "  cat experiments/comparison_report.csv"
