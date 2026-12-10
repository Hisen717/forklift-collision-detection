# 自动标注系统

## 概述

本系统实现了零人工标注的自动化标注方案，使用预训练YOLO模型和规则引擎自动生成叉车碰撞检测数据集。

## 特性

- ✅ **零人工标注**: 完全自动化的标注流程
- ✅ **多模型集成**: 支持多个YOLO模型投票提高准确性
- ✅ **碰撞场景识别**: 基于规则的碰撞检测和风险评估
- ✅ **质量控制**: 自动质量检查和评估报告
- ✅ **YOLO格式**: 生成标准YOLO格式数据集

## 目录结构

```
auto_labeling/
├── yolo_auto_label.py        # YOLO自动标注
├── ensemble_labeling.py      # 多模型集成标注
├── collision_labeling.py     # 碰撞场景标注
├── quality_check.py          # 质量检查
├── data_preprocessing.py     # 数据预处理
├── main_pipeline.py          # 主流程脚本
├── requirements.txt          # 依赖包
└── README.md                 # 本文档
```

## 安装

```bash
cd auto_labeling
pip install -r requirements.txt
```

## 使用方法

### 1. 快速开始（一键运行）

```bash
python main_pipeline.py \
    --image_dir /path/to/raw/images \
    --output_dir /path/to/output
```

### 2. 使用多模型集成（提高质量）

```bash
python main_pipeline.py \
    --image_dir /path/to/raw/images \
    --output_dir /path/to/output \
    --use_ensemble \
    --conf 0.7
```

### 3. 使用配置文件

创建配置文件 `config.json`:

```json
{
  "raw_image_dir": "/path/to/images",
  "output_dir": "/path/to/output",
  "yolo_model": "yolov8x.pt",
  "use_ensemble": true,
  "ensemble_models": ["yolov8x.pt", "yolov8l.pt"],
  "conf_threshold": 0.7,
  "iou_threshold": 0.5,
  "collision_distance": 50,
  "image_size": 640,
  "train_ratio": 0.7,
  "val_ratio": 0.2,
  "test_ratio": 0.1,
  "class_names": ["person", "vehicle"]
}
```

运行:

```bash
python main_pipeline.py --config config.json
```

## 模块说明

### 1. YOLO自动标注 (yolo_auto_label.py)

使用预训练YOLOv8模型检测图像中的目标并生成YOLO格式标注。

**支持的类别**:
- person (人)
- vehicle (车辆: car, truck, bus)

**使用示例**:

```bash
python yolo_auto_label.py \
    --image_dir /path/to/images \
    --output_dir /path/to/labels \
    --model yolov8x.pt \
    --conf 0.7
```

### 2. 多模型集成标注 (ensemble_labeling.py)

使用多个YOLO模型进行投票，提高标注质量和一致性。

**特点**:
- 多模型检测结果投票
- IoU阈值过滤
- 置信度加权平均

**使用示例**:

```bash
python ensemble_labeling.py \
    --image_dir /path/to/images \
    --output_dir /path/to/labels \
    --models yolov8x.pt yolov8l.pt \
    --conf 0.6 \
    --iou 0.5
```

### 3. 碰撞场景标注 (collision_labeling.py)

基于规则的碰撞检测，自动识别危险场景并评估风险等级。

**风险等级**:
- `critical`: 极高风险（距离 < 25像素）
- `high`: 高风险（距离 < 50像素）
- `medium`: 中等风险（距离 < 100像素）
- `low`: 低风险（距离 < 150像素）
- `safe`: 安全

**使用示例**:

```bash
python collision_labeling.py \
    --image_dir /path/to/images \
    --label_dir /path/to/labels \
    --output_dir /path/to/collision_jsons \
    --distance 50
```

### 4. 质量检查 (quality_check.py)

验证标注质量并生成详细的评估报告。

**检查项**:
- 标注文件格式
- 坐标范围有效性
- 边界框大小合理性
- 类别分布统计

**使用示例**:

```bash
python quality_check.py \
    --image_dir /path/to/images \
    --label_dir /path/to/labels \
    --output_dir /path/to/reports
```

### 5. 数据预处理 (data_preprocessing.py)

图像预处理、数据集划分和YOLO格式转换。

**功能**:
- 图像resize (640x640)
- 保持宽高比填充
- 数据集划分 (train/val/test)
- 生成data.yaml配置

**使用示例**:

```bash
python data_preprocessing.py \
    --image_dir /path/to/images \
    --label_dir /path/to/labels \
    --output_dir /path/to/datasets \
    --size 640 \
    --train_ratio 0.7 \
    --val_ratio 0.2 \
    --test_ratio 0.1
```

## 输出结构

运行完整流程后，输出目录结构如下:

```
output/
├── datasets/
│   ├── images/
│   │   ├── train/          # 训练集图像
│   │   ├── val/            # 验证集图像
│   │   └── test/           # 测试集图像
│   ├── labels/
│   │   ├── train/          # 训练集标注
│   │   ├── val/            # 验证集标注
│   │   └── test/           # 测试集标注
│   └── data.yaml           # YOLO数据集配置
├── collision_jsons/        # 碰撞场景JSON
├── quality_reports/        # 质量评估报告
│   ├── quality_report.txt
│   ├── class_distribution.png
│   └── box_size_distribution.png
├── temp_labels/            # 临时标注文件
└── labeling_summary.json   # 流程摘要
```

## 配置参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `yolo_model` | YOLO模型路径 | `yolov8x.pt` |
| `conf_threshold` | 置信度阈值 | `0.7` |
| `iou_threshold` | IoU阈值（集成标注） | `0.5` |
| `collision_distance` | 碰撞距离阈值（像素） | `50` |
| `image_size` | 目标图像尺寸 | `640` |
| `train_ratio` | 训练集比例 | `0.7` |
| `val_ratio` | 验证集比例 | `0.2` |
| `test_ratio` | 测试集比例 | `0.1` |

## 性能优化建议

1. **GPU加速**: 确保安装了CUDA版本的PyTorch以加速推理
2. **批处理**: 对于大规模数据集，可以分批处理
3. **模型选择**:
   - `yolov8x.pt`: 最高精度，速度较慢
   - `yolov8l.pt`: 平衡精度和速度
   - `yolov8m.pt`: 更快速度，精度略低

## 常见问题

### Q: 如何提高标注质量？

A:
1. 使用多模型集成 (`--use_ensemble`)
2. 提高置信度阈值 (`--conf 0.8`)
3. 使用更大的YOLO模型 (yolov8x)

### Q: 检测不到叉车怎么办？

A: COCO数据集没有叉车类别，系统将truck作为替代。建议后续使用检测到的vehicle标注进行微调训练。

### Q: 如何处理低质量标注？

A: 查看质量报告，根据质量分数决定是否需要：
- 调整置信度阈值
- 使用集成标注
- 手动筛选高质量样本

## 下一步

1. **模型微调**: 使用自动标注的数据训练叉车专用检测模型
2. **主动学习**: 选择高不确定性样本进行人工复核
3. **数据增强**: 使用数据增强扩充训练集

## 技术支持

如有问题，请查看:
- 质量报告: `output/quality_reports/quality_report.txt`
- 流程摘要: `output/labeling_summary.json`
- 日志输出: 运行时的控制台输出

## 许可证

本项目遵循项目主许可证。
