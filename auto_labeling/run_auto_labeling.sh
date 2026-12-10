#!/bin/bash

# 自动标注快速启动脚本

echo "=========================================="
echo "叉车碰撞检测 - 自动标注系统"
echo "=========================================="
echo ""

# 检查Python环境
if ! command -v python &> /dev/null; then
    echo "错误: 未找到Python环境"
    exit 1
fi

# 安装依赖
echo "步骤1: 安装依赖包..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "错误: 依赖安装失败"
    exit 1
fi

echo "✓ 依赖安装完成"
echo ""

# 设置路径
RAW_IMAGE_DIR="${1:-../raw_images}"
OUTPUT_DIR="${2:-../auto_labeling_output}"

echo "步骤2: 配置参数"
echo "  原始图像目录: $RAW_IMAGE_DIR"
echo "  输出目录: $OUTPUT_DIR"
echo ""

# 检查图像目录
if [ ! -d "$RAW_IMAGE_DIR" ]; then
    echo "警告: 图像目录不存在，创建示例目录..."
    mkdir -p "$RAW_IMAGE_DIR"
    echo "请将原始图像放入: $RAW_IMAGE_DIR"
    echo ""
fi

# 询问是否使用集成标注
read -p "是否使用多模型集成标注？(提高质量但速度较慢) [y/N]: " use_ensemble

ENSEMBLE_FLAG=""
if [[ $use_ensemble =~ ^[Yy]$ ]]; then
    ENSEMBLE_FLAG="--use_ensemble"
    echo "✓ 将使用多模型集成标注"
else
    echo "✓ 将使用单模型标注"
fi

echo ""
echo "步骤3: 开始自动标注流程..."
echo "=========================================="
echo ""

# 运行主流程
python main_pipeline.py \
    --image_dir "$RAW_IMAGE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    $ENSEMBLE_FLAG \
    --conf 0.7

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ 自动标注完成！"
    echo "=========================================="
    echo ""
    echo "输出文件位置:"
    echo "  - 数据集: $OUTPUT_DIR/datasets/"
    echo "  - 质量报告: $OUTPUT_DIR/quality_reports/"
    echo "  - 碰撞场景: $OUTPUT_DIR/collision_jsons/"
    echo ""
    echo "下一步:"
    echo "  1. 查看质量报告: cat $OUTPUT_DIR/quality_reports/quality_report.txt"
    echo "  2. 开始模型训练: 使用 $OUTPUT_DIR/datasets/data.yaml"
    echo ""
else
    echo ""
    echo "✗ 自动标注失败，请检查错误信息"
    exit 1
fi
