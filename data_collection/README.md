# 数据收集系统使用指南

## 概述

本系统实现了混合数据收集策略，通过公开数据集、视频爬取和数据增强三种方式自动收集训练数据，无需人工标注。

## 目录结构

```
data_collection/
├── download_coco.py          # COCO数据集下载器
├── download_open_images.py   # Open Images下载器
├── crawl_youtube.py          # YouTube视频爬虫
├── crawl_bilibili.py         # B站视频爬虫
├── video_to_frames.py        # 视频抽帧工具
├── data_augmentation.py      # 数据增强工具
├── dataset_manager.py        # 数据集管理器
├── run_collection.py         # 主执行脚本
└── requirements.txt          # 依赖包

datasets/
├── raw/                      # 原始数据
│   ├── coco/
│   ├── open_images/
│   ├── youtube/
│   └── bilibili/
├── processed/                # 处理后数据
│   ├── coco/
│   ├── open_images/
│   ├── video_frames/
│   └── augmented/
├── final/                    # 最终数据集
│   ├── train/
│   └── val/
└── statistics.json           # 数据统计
```

## 安装依赖

```bash
cd data_collection
pip install -r requirements.txt
```

## 快速开始

### 方式1: 一键执行（推荐）

```bash
# 预算模式（约5000张图像，推荐）
python run_collection.py --output ../datasets --budget

# 完整模式（约10000张图像）
python run_collection.py --output ../datasets
```

### 方式2: 分阶段执行

```bash
# 阶段1: 公开数据集（70%）
python run_collection.py --output ../datasets --phase 1

# 阶段2: 视频爬取（20%）
python run_collection.py --output ../datasets --phase 2

# 阶段3: 数据增强（10%）
python run_collection.py --output ../datasets --phase 3

# 阶段4: 数据集管理
python run_collection.py --output ../datasets --phase 4
```

## 各模块详细说明

### 1. COCO数据集下载器

下载COCO数据集中与叉车、人员、车辆相关的类别。

```bash
python download_coco.py --output ../datasets --max-images 2000
```

**目标类别:**
- person（人员）
- car, truck, bus（车辆）
- bicycle, motorcycle（两轮车）

**输出:**
- `processed/coco/images/` - 图像文件
- `processed/coco/annotations/` - COCO格式标注

### 2. Open Images下载器

下载Open Images数据集中的工业场景和叉车图像。

```bash
python download_open_images.py \
    --output ../datasets \
    --max-images 1500 \
    --workers 8
```

**目标类别:**
- Forklift（叉车）
- Warehouse（仓库）
- Person, Car, Truck等

**特点:**
- 并行下载（8线程）
- 自动重试失败的下载
- 包含边界框标注

### 3. YouTube视频爬虫

爬取YouTube上的叉车作业和仓库操作视频。

```bash
python crawl_youtube.py --output ../datasets --max-videos 10
```

**搜索关键词:**
- forklift warehouse operation
- forklift safety training
- warehouse forklift accident
- forklift near miss

**输出:**
- `raw/youtube/videos/` - 视频文件（720p）
- `raw/youtube/metadata/` - 视频元数据

### 4. B站视频爬虫

爬取B站上的叉车和仓库相关视频。

```bash
python crawl_bilibili.py --output ../datasets --max-videos 10
```

**搜索关键词:**
- 叉车作业
- 叉车安全
- 仓库管理
- 叉车培训

**注意:** 需要安装 `you-get`

### 5. 视频抽帧工具

将视频转换为训练图像。

```bash
python video_to_frames.py \
    --video-dir ../datasets/raw/youtube/videos \
    --output ../datasets \
    --fps 1.0
```

**参数:**
- `--fps`: 抽帧频率（每秒帧数），默认1.0
- 自动去重（基于图像哈希）
- 输出JPEG格式（质量95）

### 6. 数据增强工具

对现有图像进行增强以扩充数据集。

```bash
python data_augmentation.py \
    --input ../datasets/processed/coco/images \
    --output ../datasets \
    --aug-per-image 3
```

**增强方法:**
- 几何变换：翻转、旋转、缩放
- 颜色变换：亮度、对比度、色调
- 模糊和噪声：运动模糊、高斯模糊、噪声
- 光照变化：阴影、雾效
- 图像质量：压缩

**模式:**
- 标准模式：强增强
- 轻度模式（`--light`）：轻度增强

### 7. 数据集管理器

统一管理和统计所有数据源。

```bash
# 生成统计报告
python dataset_manager.py --datasets-dir ../datasets --action stats

# 合并数据集
python dataset_manager.py --datasets-dir ../datasets --action merge

# 完整流程
python dataset_manager.py --datasets-dir ../datasets --action full
```

**功能:**
- 收集所有数据源的统计信息
- 合并数据集并划分训练/验证集（8:2）
- 生成详细的数据质量报告

## 数据收集策略

### 预算模式（推荐，总预算500元）

| 数据源 | 数量 | 占比 | 说明 |
|--------|------|------|------|
| COCO | 1500张 | 30% | 人员、车辆检测 |
| Open Images | 1000张 | 20% | 叉车、仓库场景 |
| YouTube视频 | 5个 | 10% | 约500帧 |
| B站视频 | 5个 | 10% | 约500帧 |
| 数据增强 | 1500张 | 30% | 2x增强 |
| **总计** | **5000张** | **100%** | |

### 完整模式

| 数据源 | 数量 | 占比 |
|--------|------|------|
| COCO | 3000张 | 30% |
| Open Images | 2000张 | 20% |
| YouTube视频 | 15个 | 10% |
| B站视频 | 15个 | 10% |
| 数据增强 | 3000张 | 30% |
| **总计** | **10000张** | **100%** |

## 数据质量保证

1. **自动去重**: 基于图像哈希去除重复图像
2. **分辨率检查**: 过滤低分辨率图像
3. **场景多样性**: 多个数据源保证场景多样性
4. **标注质量**: 使用公开数据集的高质量标注

## 预期输出

执行完成后，`datasets/final/` 目录包含:

```
final/
├── train/
│   └── images/          # 约4000张训练图像
└── val/
    └── images/          # 约1000张验证图像
```

## 常见问题

### Q1: 下载速度慢怎么办？

A:
- 使用代理或VPN
- 增加并行下载线程数（`--workers`）
- 分批次下载

### Q2: 视频下载失败？

A:
- 检查网络连接
- 确认已安装 `yt-dlp` 和 `you-get`
- 某些视频可能有地区限制

### Q3: 内存不足？

A:
- 使用预算模式（`--budget`）
- 减少 `--max-images` 参数
- 分阶段执行

### Q4: 如何验证数据质量？

A:
```bash
# 查看统计报告
cat ../datasets/statistics.json

# 手动检查图像
ls ../datasets/final/train/images/ | head -20
```

## 下一步

数据收集完成后，进行:

1. **自动标注**: 使用预训练模型生成标注
2. **数据清洗**: 过滤低质量图像
3. **模型训练**: 使用收集的数据训练检测模型

## 技术支持

如遇问题，请检查:
1. 依赖包是否正确安装
2. 网络连接是否正常
3. 磁盘空间是否充足（建议至少50GB）
