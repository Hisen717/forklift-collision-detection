# 预训练数据集下载指南

## 推荐方案（快速迭代 + 节省预算）

### 方案A: Kaggle数据集（推荐*****）
**优点**: 直接下载，质量高，规模适中
**步骤**:
1. 运行: `python download_pretrain_datasets.py --setup-kaggle`
2. 搜索: `python download_pretrain_datasets.py --search-kaggle`
3. 下载: `python download_pretrain_datasets.py --download-kaggle <dataset-name>`

**推荐数据集**:
- `aryashah2k/highway-accident-detection-dataset` (~500视频)
- `swaptr/car-crash-dataset` (~1000视频)

### 方案B: DoTA数据集（学术标准）
**优点**: 学术界广泛使用，标注完整
**步骤**:
1. 运行: `python download_pretrain_datasets.py --download-dota`
2. 按照README说明下载视频
3. 建议采样1000个视频（避免过大）

### 方案C: YouTube精选（补充）
**优点**: 免费，可自定义
**步骤**:
1. 运行: `python download_pretrain_datasets.py --setup-youtube`
2. 编辑播放列表文件
3. 运行: `python download_pretrain_datasets.py --download-youtube --max-videos 200`

## 最终推荐配置

**总视频数: 1000-1500个**
- Kaggle数据集: 800个（主力）
- YouTube精选: 200个（补充多样性）

**预估总大小: 8-12 GB**
**GPU训练时间: 2-4小时（预训练）**

## 快速开始

```bash
# 1. 设置Kaggle API
python download_pretrain_datasets.py --setup-kaggle

# 2. 搜索并下载数据集
python download_pretrain_datasets.py --search-kaggle
python download_pretrain_datasets.py --download-kaggle <dataset-name>

# 3. 开始预训练
python analysis/few_shot/pretrain.py --data-dir datasets/pretrain/kaggle
```
