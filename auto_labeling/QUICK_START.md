# Auto-Labeling Quick Start Guide

## Prerequisites

```bash
cd auto_labeling
pip install -r requirements.txt
```

## Pre-download Models (Recommended)

```bash
# Download models before running (avoids slow download during execution)
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"  # 6.2MB, fast
python -c "from ultralytics import YOLO; YOLO('yolov8x.pt')"  # 130MB, accurate
```

## Quick Start (One Command)

```bash
# Basic usage with default settings
python main_pipeline.py \
    --image_dir ../datasets/raw/images \
    --output_dir ../datasets/processed \
    --conf 0.7
```

## GPU Optimized (Recommended for Production)

```bash
# Use larger model for better accuracy
python main_pipeline.py \
    --image_dir ../datasets/raw/images \
    --output_dir ../datasets/processed \
    --model yolov8x.pt \
    --conf 0.7 \
    --use_ensemble

# Expected time for 5000 images: 8-15 minutes
```

## CPU Mode (Fallback)

```bash
# Automatically uses CPU if no GPU available
python main_pipeline.py \
    --image_dir ../datasets/raw/images \
    --output_dir ../datasets/processed \
    --model yolov8n.pt \
    --conf 0.5

# Expected time for 5000 images: 42-83 minutes
```

## Step-by-Step Execution

### Step 1: YOLO Auto-Labeling

```bash
python yolo_auto_label.py \
    --image_dir ../datasets/raw/images \
    --output_dir ./temp_labels \
    --model yolov8x.pt \
    --conf 0.7

# Output: YOLO format labels (.txt files)
# Time: 4-8 minutes (GPU) for 5000 images
```

### Step 2: Collision Scene Detection

```bash
python collision_labeling.py \
    --image_dir ../datasets/raw/images \
    --label_dir ./temp_labels \
    --output_dir ./collision_jsons \
    --distance 50

# Output: Collision scene JSON files
# Time: 1-2 minutes for 5000 images
```

### Step 3: Quality Check

```bash
python quality_check.py \
    --image_dir ../datasets/raw/images \
    --label_dir ./temp_labels \
    --output_dir ./quality_reports

# Output: Quality report and visualizations
# Time: 1-2 minutes for 5000 images
```

### Step 4: Data Preprocessing

```bash
python data_preprocessing.py \
    --image_dir ../datasets/raw/images \
    --label_dir ./temp_labels \
    --output_dir ../datasets/processed \
    --size 640 \
    --train_ratio 0.7 \
    --val_ratio 0.2 \
    --test_ratio 0.1

# Output: YOLO dataset structure with train/val/test splits
# Time: 2-3 minutes for 5000 images
```

## Configuration Options

### Model Selection

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| yolov8n.pt | 6MB | Fastest | Good | Testing, CPU mode |
| yolov8m.pt | 50MB | Fast | Better | Balanced |
| yolov8x.pt | 130MB | Slower | Best | Production, GPU |

### Confidence Threshold

- **0.5**: High recall, more detections (may include false positives)
- **0.7**: Balanced (recommended)
- **0.8**: High precision, fewer false positives

### Batch Size (GPU Memory)

| Batch Size | GPU Memory | Recommended For |
|------------|------------|-----------------|
| 1 | ~1GB | Low-end GPU |
| 8 | ~2-3GB | Standard GPU (GTX 1060, RTX 2060) |
| 16 | ~4-6GB | High-end GPU (RTX 3070, 3080) |
| 32 | ~8-12GB | Professional GPU (RTX 3090, A100) |

## Troubleshooting

### Model Download Slow

```bash
# Pre-download models before running
python -c "from ultralytics import YOLO; YOLO('yolov8x.pt')"
```

### GPU Out of Memory

```bash
# Use smaller model
python main_pipeline.py --model yolov8n.pt ...

# Or use CPU mode (automatic fallback)
```

### Corrupted Images

The system automatically skips corrupted images and logs them. Check the output for failed images list.

### Disk Space

Ensure you have enough disk space:
- Raw images: ~5GB (5000 images)
- Labels: ~50MB
- Processed dataset: ~10GB (with resized images)

## Performance Expectations

### 5000 Images Processing Time

| Stage | GPU Mode | CPU Mode |
|-------|----------|----------|
| YOLO Labeling | 4-8 min | 42-83 min |
| Collision Detection | 1-2 min | 1-2 min |
| Quality Check | 1-2 min | 1-2 min |
| Data Preprocessing | 2-3 min | 2-3 min |
| **Total** | **8-15 min** | **48-90 min** |

## Output Structure

```
output/
├── datasets/
│   ├── images/
│   │   ├── train/          # 70% (3500 images)
│   │   ├── val/            # 20% (1000 images)
│   │   └── test/           # 10% (500 images)
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── data.yaml           # YOLO dataset config
├── collision_jsons/        # Collision scene metadata
├── quality_reports/        # Quality assessment
│   ├── quality_report.txt
│   ├── class_distribution.png
│   └── box_size_distribution.png
└── labeling_summary.json   # Overall statistics
```

## Next Steps

After auto-labeling:

1. **Review Quality Report**: Check `quality_reports/quality_report.txt`
2. **Inspect Samples**: Use `visualize_labels.py` to view labeled images
3. **Train Model**: Use the processed dataset for YOLO training
4. **Iterate**: Adjust confidence threshold if needed based on quality report

## Support

For issues or questions:
- Check logs in console output
- Review quality report for dataset statistics
- See main README.md for detailed documentation
