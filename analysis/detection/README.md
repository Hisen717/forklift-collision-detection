# YOLO检测集成模块

本模块集成YOLOv8m目标检测模型，实现叉车碰撞场景中的目标检测、跟踪和空间关系分析。

## 功能特性

### 1. YOLOv8m目标检测
- 检测叉车、人员、货架、货物四类目标
- 支持单帧和批量检测
- 提取检测特征向量供融合网络使用

### 2. DeepSORT目标跟踪
- 基于卡尔曼滤波的运动预测
- IOU匹配策略
- 轨迹管理和ID分配

### 3. 空间关系分析
- 计算目标间距离
- 估算相对速度
- 计算碰撞角度
- 预测碰撞时间(TTC)

### 4. 可视化
- 绘制检测框和跟踪ID
- 显示空间关系连线
- 速度向量可视化
- 统计信息面板

## 使用方法

### 基本使用

```python
from analysis.detection import DetectionPipeline

# 创建检测管道
pipeline = DetectionPipeline(
    model_path='path/to/best.pt',
    conf_threshold=0.5,
    device='cuda',
    enable_tracking=True
)

# 处理视频
results = pipeline.process_video(
    video_path='input.mp4',
    output_path='output.mp4',
    visualize=True
)

# 提取特征用于融合网络
features = pipeline.get_features_for_fusion(results)
```

### 单帧处理

```python
from analysis.detection import YOLODetector, DeepSORTTracker, SpatialAnalyzer

# 初始化组件
detector = YOLODetector('best.pt')
tracker = DeepSORTTracker()
analyzer = SpatialAnalyzer(frame_width=1920, frame_height=1080)

# 处理单帧
detections = detector.detect(frame)
tracks = tracker.update(detections)
spatial_features = analyzer.extract_spatial_features(detections, tracks)
```

## 输出格式

### 检测结果
```python
{
    'bbox': [x1, y1, x2, y2],
    'confidence': 0.95,
    'class_id': 0,
    'class_name': 'forklift'
}
```

### 跟踪结果
```python
{
    'track_id': 1,
    'bbox': [x1, y1, x2, y2],
    'class_id': 0,
    'confidence': 0.95
}
```

### 空间特征
```python
{
    'distance': 0.25,
    'relative_velocity': (0.1, -0.05),
    'collision_angle': 1.57,
    'time_to_collision': 2.5
}
```

## 文件说明

- `yolo_detector.py`: YOLOv8m检测器
- `tracker.py`: DeepSORT跟踪器
- `spatial_analyzer.py`: 空间关系分析器
- `visualizer.py`: 可视化工具
- `pipeline.py`: 完整检测管道
- `detection_example.py`: 使用示例

## 依赖

- ultralytics (YOLOv8)
- torch
- opencv-python
- numpy

## 模型路径

默认YOLO模型路径: `./datasets/train2/weights/best.pt`
