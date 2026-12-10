#!/bin/bash

# ==========================================
# 叉车碰撞检测 - 模型调参实验启动脚本
# YOLOv8 参数优化方案
# ==========================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 配置
DATA_CONFIG="configs/forklift.yaml"
OUTPUT_DIR="experiments"
DEVICE="0"
VERBOSE="True"

# 实验配置数组
declare -A EXPERIMENTS

# 第一阶段：模型升级（YOLOv8s）
EXPERIMENTS[exp04_yolov8s_upgrade]="
model=yolov8s.pt
epochs=200
batch=32
imgsz=640
optimizer=AdamW
lr0=0.001
lrf=0.01
box=7.5
cls=0.5
dfl=1.5
patience=50
close_mosaic=10
"

# 第二阶段：数据增强优化
EXPERIMENTS[exp05_enhanced_augment]="
model=yolov8s.pt
epochs=200
batch=32
imgsz=640
optimizer=AdamW
lr0=0.001
lrf=0.01
box=7.5
cls=0.5
dfl=1.5
patience=50
close_mosaic=10
hsv_h=0.015
hsv_s=0.7
hsv_v=0.4
degrees=10
translate=0.2
scale=0.7
shear=0.2
perspective=0.0
flipud=0.5
fliplr=0.5
mosaic=1.0
mixup=0.1
copy_paste=0.1
"

# 第三阶段：损失函数调整
EXPERIMENTS[exp06_loss_tuning]="
model=yolov8s.pt
epochs=200
batch=32
imgsz=640
optimizer=AdamW
lr0=0.001
lrf=0.01
box=10.0
cls=1.0
dfl=2.0
patience=50
close_mosaic=10
hsv_h=0.015
hsv_s=0.7
hsv_v=0.4
degrees=10
translate=0.2
scale=0.7
shear=0.2
perspective=0.0
flipud=0.5
fliplr=0.5
mosaic=1.0
mixup=0.1
copy_paste=0.1
"

# 第四阶段：输入分辨率提升
EXPERIMENTS[exp07_higher_resolution]="
model=yolov8s.pt
epochs=200
batch=24
imgsz=832
optimizer=AdamW
lr0=0.001
lrf=0.01
box=10.0
cls=1.0
dfl=2.0
patience=50
close_mosaic=10
hsv_h=0.015
hsv_s=0.7
hsv_v=0.4
degrees=10
translate=0.2
scale=0.7
shear=0.2
perspective=0.0
flipud=0.5
fliplr=0.5
mosaic=1.0
mixup=0.1
copy_paste=0.1
"

# 第五阶段：学习率优化
EXPERIMENTS[exp08_lr_optimization]="
model=yolov8s.pt
epochs=250
batch=32
imgsz=832
optimizer=AdamW
lr0=0.002
lrf=0.001
box=10.0
cls=1.0
dfl=2.0
patience=60
close_mosaic=15
warmup_epochs=5.0
hsv_h=0.015
hsv_s=0.7
hsv_v=0.4
degrees=10
translate=0.2
scale=0.7
shear=0.2
perspective=0.0
flipud=0.5
fliplr=0.5
mosaic=1.0
mixup=0.1
copy_paste=0.1
"

# 实验描述
declare -A DESCRIPTIONS
DESCRIPTIONS[exp04_yolov8s_upgrade]="模型升级：YOLOv8s（从YOLOv8n升级，预期提升5-8%）"
DESCRIPTIONS[exp05_enhanced_augment]="数据增强优化：增强旋转、平移、缩放、混合增强（预期提升3-5%）"
DESCRIPTIONS[exp06_loss_tuning]="损失函数调整：增加定位和DFL权重（预期提升2-4%）"
DESCRIPTIONS[exp07_higher_resolution]="分辨率提升：从640提升到832（预期提升2-3%）"
DESCRIPTIONS[exp08_lr_optimization]="学习率优化：调整学习率策略和预热（预期提升1-2%）"

# 预期耗时（小时）
declare -A DURATIONS
DURATIONS[exp04_yolov8s_upgrade]="2.5"
DURATIONS[exp05_enhanced_augment]="2.5"
DURATIONS[exp06_loss_tuning]="2.5"
DURATIONS[exp07_higher_resolution]="3.0"
DURATIONS[exp08_lr_optimization]="3.5"

# 打印标题
print_header() {
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}叉车碰撞检测 - 模型调参实验启动脚本${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
}

# 检查依赖
check_dependencies() {
    echo -e "${YELLOW}检查依赖...${NC}"

    # 检查Python
    if ! command -v python &> /dev/null; then
        echo -e "${RED}❌ Python未安装${NC}"
        exit 1
    fi

    # 检查ultralytics
    if ! python -c "import ultralytics" 2>/dev/null; then
        echo -e "${RED}❌ ultralytics未安装${NC}"
        exit 1
    fi

    # 检查数据集
    if [ ! -f "$DATA_CONFIG" ]; then
        echo -e "${RED}❌ 数据集配置文件不存在: $DATA_CONFIG${NC}"
        exit 1
    fi

    echo -e "${GREEN}✓ 依赖检查完成${NC}"
    echo ""
}

# 检查GPU
check_gpu() {
    echo -e "${YELLOW}检查GPU...${NC}"
    python -c "
import torch
if torch.cuda.is_available():
    print(f'✓ GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB')
else:
    print('⚠ 未检测到GPU，将使用CPU（速度会很慢）')
"
    echo ""
}

# 显示菜单
show_menu() {
    echo -e "${YELLOW}请选择运行模式:${NC}"
    echo ""
    echo "1) 运行全部5个实验 (预计14小时, 推荐)"
    echo "2) 运行快速实验 (exp04+exp05, 预计5小时)"
    echo "3) 运行关键实验 (exp04+exp06, 预计5小时)"
    echo "4) 运行高级实验 (exp07+exp08, 预计6.5小时)"
    echo "5) 自定义选择"
    echo "6) 仅查看配置"
    echo ""
    read -p "请输入选项 (1-6): " choice
}

# 显示实验配置
show_experiment_config() {
    local exp_name=$1
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}实验: $exp_name${NC}"
    echo -e "${YELLOW}描述: ${DESCRIPTIONS[$exp_name]}${NC}"
    echo -e "${YELLOW}预计耗时: ${DURATIONS[$exp_name]} 小时${NC}"
    echo -e "${BLUE}配置参数:${NC}"
    echo "${EXPERIMENTS[$exp_name]}" | grep -v '^$' | sed 's/^/  /'
    echo ""
}

# 构建YOLO命令
build_yolo_command() {
    local exp_name=$1
    local params="${EXPERIMENTS[$exp_name]}"

    local cmd="yolo detect train data=$DATA_CONFIG project=$OUTPUT_DIR name=$exp_name device=$DEVICE amp=True verbose=$VERBOSE plots=True exist_ok=True pretrained=True cos_lr=True"

    # 添加所有参数
    while IFS= read -r line; do
        line=$(echo "$line" | xargs)  # 去除前后空格
        if [ -n "$line" ]; then
            cmd="$cmd $line"
        fi
    done <<< "$params"

    echo "$cmd"
}

# 运行单个实验
run_experiment() {
    local exp_name=$1
    local exp_num=$2
    local total=$3

    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}进度: [$exp_num/$total]${NC}"
    echo ""

    show_experiment_config "$exp_name"

    local cmd=$(build_yolo_command "$exp_name")

    echo -e "${YELLOW}执行命令:${NC}"
    echo "$cmd"
    echo ""

    # 记录开始时间
    local start_time=$(date +%s)

    # 执行命令
    eval "$cmd"

    # 计算耗时
    local end_time=$(date +%s)
    local duration=$((($end_time - $start_time) / 60))

    echo -e "${GREEN}✓ 实验 $exp_name 完成 (耗时: ${duration}分钟)${NC}"
    echo ""
}

# 提取最佳结果
extract_best_results() {
    local exp_name=$1
    local results_file="$OUTPUT_DIR/$exp_name/results.csv"

    if [ -f "$results_file" ]; then
        # 提取最后一行的mAP50和mAP50-95
        tail -1 "$results_file" | awk -F',' '{print $7, $8}' 2>/dev/null || echo "N/A N/A"
    else
        echo "N/A N/A"
    fi
}

# 生成结果汇总
generate_summary() {
    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}📊 实验结果汇总${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""

    echo -e "${YELLOW}实验名称${NC} | ${YELLOW}mAP50${NC} | ${YELLOW}mAP50-95${NC} | ${YELLOW}状态${NC}"
    echo "---|---|---|---"

    for exp_name in "${!EXPERIMENTS[@]}"; do
        if [ -d "$OUTPUT_DIR/$exp_name" ]; then
            local results=$(extract_best_results "$exp_name")
            echo "$exp_name | $results | ✓"
        fi
    done

    echo ""
    echo -e "${BLUE}目标指标:${NC}"
    echo "  • mAP50-95: 0.50-0.58 (当前基线: 0.451)"
    echo "  • mAP50: 0.75-0.80 (当前基线: 0.722)"
    echo "  • Recall: >0.70 (当前基线: 0.72)"
    echo ""
}

# 自定义选择
custom_selection() {
    echo -e "${YELLOW}可用实验:${NC}"
    local i=1
    for exp_name in "${!EXPERIMENTS[@]}"; do
        echo "$i) $exp_name - ${DESCRIPTIONS[$exp_name]}"
        ((i++))
    done
    echo ""
    read -p "请输入要运行的实验编号（用空格分隔，如 1 2 3）: " selected_indices

    SELECTED_EXPERIMENTS=()
    for idx in $selected_indices; do
        local i=1
        for exp_name in "${!EXPERIMENTS[@]}"; do
            if [ $i -eq $idx ]; then
                SELECTED_EXPERIMENTS+=("$exp_name")
                break
            fi
            ((i++))
        done
    done
}

# 仅查看配置
view_configs_only() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}📋 所有实验配置${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""

    for exp_name in "${!EXPERIMENTS[@]}"; do
        show_experiment_config "$exp_name"
    done

    echo -e "${YELLOW}💡 建议执行顺序:${NC}"
    echo "1. exp04_yolov8s_upgrade (最关键，模型升级)"
    echo "2. exp05_enhanced_augment (数据增强优化)"
    echo "3. exp06_loss_tuning (损失函数调整)"
    echo "4. exp07_higher_resolution (分辨率提升)"
    echo "5. exp08_lr_optimization (学习率优化)"
    echo ""
}

# 主函数
main() {
    print_header
    check_dependencies
    check_gpu

    show_menu

    SELECTED_EXPERIMENTS=()

    case $choice in
        1)
            echo -e "${GREEN}将运行全部5个实验${NC}"
            SELECTED_EXPERIMENTS=("exp04_yolov8s_upgrade" "exp05_enhanced_augment" "exp06_loss_tuning" "exp07_higher_resolution" "exp08_lr_optimization")
            ;;
        2)
            echo -e "${GREEN}将运行快速实验 (exp04+exp05)${NC}"
            SELECTED_EXPERIMENTS=("exp04_yolov8s_upgrade" "exp05_enhanced_augment")
            ;;
        3)
            echo -e "${GREEN}将运行关键实验 (exp04+exp06)${NC}"
            SELECTED_EXPERIMENTS=("exp04_yolov8s_upgrade" "exp06_loss_tuning")
            ;;
        4)
            echo -e "${GREEN}将运行高级实验 (exp07+exp08)${NC}"
            SELECTED_EXPERIMENTS=("exp07_higher_resolution" "exp08_lr_optimization")
            ;;
        5)
            custom_selection
            ;;
        6)
            view_configs_only
            exit 0
            ;;
        *)
            echo -e "${RED}❌ 无效选项${NC}"
            exit 1
            ;;
    esac

    if [ ${#SELECTED_EXPERIMENTS[@]} -eq 0 ]; then
        echo -e "${RED}❌ 未选择任何实验${NC}"
        exit 1
    fi

    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}批量训练实验开始${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo -e "${YELLOW}总实验数: ${#SELECTED_EXPERIMENTS[@]}${NC}"
    echo -e "${YELLOW}数据集配置: $DATA_CONFIG${NC}"
    echo -e "${YELLOW}输出目录: $OUTPUT_DIR${NC}"
    echo -e "${YELLOW}并行模式: 否（顺序执行）${NC}"
    echo ""

    # 运行选中的实验
    local exp_count=1
    for exp_name in "${SELECTED_EXPERIMENTS[@]}"; do
        run_experiment "$exp_name" "$exp_count" "${#SELECTED_EXPERIMENTS[@]}"
        ((exp_count++))
    done

    # 生成汇总
    generate_summary

    echo -e "${GREEN}✓ 所有实验完成！${NC}"
    echo ""
    echo -e "${YELLOW}📁 结果位置: $OUTPUT_DIR/${NC}"
    echo -e "${YELLOW}📊 查看TensorBoard: tensorboard --logdir $OUTPUT_DIR${NC}"
    echo ""
}

# 运行主函数
main "$@"
