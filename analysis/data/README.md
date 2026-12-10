# 数据处理管道文档

## 概述

完整的训练数据处理管道，用于处理叉车碰撞检测的标注视频数据。

## 目录结构

```
analysis/data/
├── __init__.py                 # 模块导出
├── video_parser.py             # 视频解析和标注提取
├── video_loader.py             # 视频解码和关键帧提取
├── augmentation.py             # 数据增强
├── dataset_splitter.py         # 数据集划分
├── dataset.py                  # PyTorch Dataset和DataLoader
├── statistics.py               # 数据统计报告
├── cache.py                    # 数据缓存机制
└── pipeline_example.py         # 完整管道示例
```

## 核心功能

### 1. 视频解析 (video_parser.py)

从文件名和路径自动提取标注信息：

```python
from analysis.data import VideoParser

parser = VideoParser(
    collision_video_dir="collision_videos/视频",
    normal_video_dir="normal_videos"
)

# 扫描所有视频
video_infos = parser.scan_all_videos()

# 单个视频信息
info = parser.parse_video_info("path/to/video.mp4")
# 返回: {path, filename, label, collision_type, duration, fps, width, height, frame_count}
```

支持的碰撞类型：
- collision_pedestrian (直行碰撞到人)
- collision_pedestrian_turn (转弯时撞人)
- overturn_overload (货物超载导致倾覆)
- overturn_speed (速度过快急转弯倾覆)
- collision_loss_control (失控导致碰撞)
- overturn_wide_load (货物超宽导致货架倾覆)
- collision_rack (撞击货架导致货架倾覆)
- normal (正常行驶)

### 2. 视频加载 (video_loader.py)

高效的视频解码和关键帧提取：

```python
from analysis.data import VideoLoader

loader = VideoLoader(target_fps=10, target_size=(224, 224))

# 加载完整视频
frames = loader.load_video("video.mp4", max_frames=100)  # (T, H, W, C)

# 提取关键帧（均匀采样）
keyframes = loader.extract_keyframes("video.mp4", num_frames=16)  # (16, 224, 224, 3)

# 加载视频片段
segment = loader.load_video_segment("video.mp4", start_frame=10, end_frame=50)
```

### 3. 数据增强 (augmentation.py)

多种视频数据增强方法：

```python
from analysis.data import VideoAugmentation, VideoNormalization

# 数据增强
augmentation = VideoAugmentation(p=0.5)
augmented_frames = augmentation(frames)

# 支持的增强方法：
# - temporal_crop: 时间裁剪
# - speed_change: 速度变化 (0.8x-1.2x)
# - color_jitter: 颜色抖动（亮度、对比度、饱和度）
# - horizontal_flip: 水平翻转
# - random_rotation: 随机旋转
# - random_crop: 随机裁剪

# 归一化
normalizer = VideoNormalization(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225)
)
normalized_frames = normalizer(frames)
```

### 4. 数据集划分 (dataset_splitter.py)

训练/验证/测试集划分（7:2:1），保持类别平衡：

```python
from analysis.data import DatasetSplitter

splitter = DatasetSplitter(
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    random_seed=42
)

# 划分数据集
train_set, val_set, test_set = splitter.split(video_infos)

# 保存划分结果
splitter.save_splits(train_set, val_set, test_set, "datasets/splits")

# 加载已保存的划分
train_set, val_set, test_set = DatasetSplitter.load_splits("datasets/splits")
```

### 5. PyTorch Dataset (dataset.py)

完整的PyTorch数据集和数据加载器：

```python
from analysis.data import ForkliftVideoDataset, create_dataloaders

# 创建数据集
dataset = ForkliftVideoDataset(
    video_infos=train_set,
    num_frames=16,
    target_size=(224, 224),
    augmentation=VideoAugmentation(p=0.5),
    normalize=True,
    cache_videos=False
)

# 创建数据加载器
train_loader, val_loader, test_loader = create_dataloaders(
    train_set=train_set,
    val_set=val_set,
    test_set=test_set,
    batch_size=8,
    num_workers=4,
    num_frames=16,
    target_size=(224, 224),
    cache_videos=False
)

# 使用数据加载器
for videos, labels, infos in train_loader:
    # videos: (B, C, T, H, W) tensor
    # labels: (B,) tensor
    # infos: list of dicts
    pass
```

### 6. 数据统计 (statistics.py)

生成详细的数据统计报告：

```python
from analysis.data import DataStatistics

stats = DataStatistics(video_infos)
report = stats.generate_report("datasets/statistics")

# 生成内容：
# - data_statistics.json: JSON格式统计数据
# - DATA_STATISTICS_REPORT.md: Markdown格式报告
# - label_distribution.png: 标签分布饼图
# - collision_type_distribution.png: 碰撞类型柱状图
# - duration_distribution.png: 时长分布直方图
# - resolution_distribution.png: 分辨率分布
```

统计指标：
- 基本统计（总视频数、类别分布、总时长、总帧数）
- 标签分布（正常/碰撞比例）
- 碰撞类型分布
- 视频时长统计（均值、标准差、最小值、最大值、中位数）
- 分辨率统计
- 帧率统计

### 7. 数据缓存 (cache.py)

LRU缓存机制，加速训练：

```python
from analysis.data import VideoCache

cache = VideoCache(cache_dir="datasets/cache", max_cache_size_gb=10.0)

# 获取缓存
frames = cache.get(video_path, num_frames=16, target_size=(224, 224))

# 设置缓存
cache.set(video_path, num_frames=16, target_size=(224, 224), frames=frames)

# 获取缓存信息
info = cache.get_cache_info()
# 返回: {num_cached_videos, total_size_mb, max_size_gb, usage_percent}

# 清空缓存
cache.clear()
```

## 快速开始

### 运行完整管道

```bash
cd .
python analysis/data/pipeline_example.py
```

### 自定义使用

```python
from analysis.data import (
    VideoParser,
    DatasetSplitter,
    DataStatistics,
    create_dataloaders
)

# 1. 解析视频
parser = VideoParser(collision_video_dir, normal_video_dir)
video_infos = parser.scan_all_videos()

# 2. 生成统计报告
stats = DataStatistics(video_infos)
report = stats.generate_report("output/statistics")

# 3. 划分数据集
splitter = DatasetSplitter(train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)
train_set, val_set, test_set = splitter.split(video_infos)
splitter.save_splits(train_set, val_set, test_set, "output/splits")

# 4. 创建数据加载器
train_loader, val_loader, test_loader = create_dataloaders(
    train_set, val_set, test_set,
    batch_size=8,
    num_workers=4,
    num_frames=16,
    target_size=(224, 224)
)

# 5. 训练模型
for epoch in range(num_epochs):
    for videos, labels, infos in train_loader:
        # 训练代码
        pass
```

## 技术栈

- PyTorch: 深度学习框架
- OpenCV (cv2): 视频处理
- NumPy: 数值计算
- pandas: 数据分析
- matplotlib/seaborn: 可视化
- scikit-learn: 数据划分

## 支持的视频格式

- MP4 (.mp4)
- AVI (.avi)
- MOV (.mov)

## 性能优化

1. **多线程加载**: 使用DataLoader的num_workers参数
2. **内存缓存**: 设置cache_videos=True缓存小数据集
3. **磁盘缓存**: 使用VideoCache进行持久化缓存
4. **帧率降采样**: 设置target_fps减少帧数
5. **分辨率调整**: 设置target_size减少计算量

## 注意事项

1. 视频文件名包含碰撞类型信息，会自动解析
2. 支持不同分辨率和帧率的视频
3. 数据增强仅应用于训练集
4. 缓存机制使用LRU策略自动清理
5. 建议使用SSD存储视频数据以提高加载速度

## 输出文件

```
datasets/
├── processed/
│   ├── statistics/
│   │   ├── data_statistics.json
│   │   ├── DATA_STATISTICS_REPORT.md
│   │   ├── label_distribution.png
│   │   ├── collision_type_distribution.png
│   │   ├── duration_distribution.png
│   │   └── resolution_distribution.png
│   └── splits/
│       ├── train_split.json
│       ├── val_split.json
│       ├── test_split.json
│       └── split_stats.json
└── cache/
    └── *.pkl (缓存文件)
```

## 下一步

数据处理管道完成后，可以：

1. 使用数据加载器训练视频分类模型
2. 集成到时序因果推理模块
3. 用于多模态数据融合
4. 支持少样本学习实验
