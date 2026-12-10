# 叉车碰撞检测系统 - API文档

**版本**: v1.0
**更新日期**: 2026-03-10

---

## 目录

1. [概述](#概述)
2. [快速开始](#快速开始)
3. [Python SDK](#python-sdk)
4. [REST API](#rest-api)
5. [命令行工具](#命令行工具)
6. [数据格式](#数据格式)
7. [错误处理](#错误处理)
8. [性能优化](#性能优化)

---

## 概述

本系统提供三种使用方式:
1. **Python SDK** - 直接在Python代码中调用
2. **REST API** - HTTP接口，支持任何语言调用
3. **命令行工具** - 终端命令行使用

---

## 快速开始

### 安装

```bash
# 克隆项目
git clone <repository-url>
cd forklift-collision-detection

# 安装依赖
pip install -r requirements.txt
pip install -r requirements-video-models.txt
```

### 5分钟上手

```python
from scripts.realtime_detection import CollisionDetector

# 初始化检测器
detector = CollisionDetector(
    model_path='outputs/finetune_20260310_060257/best_model.pth',
    device='cuda'
)

# 检测视频
import cv2
cap = cv2.VideoCapture('test_video.mp4')
ret, frame = cap.read()

pred, confidence, status = detector.process_frame(frame)
print(f"结果: {status}, 置信度: {confidence:.2%}")
```

---

## Python SDK

### 1. 实时检测器

#### 初始化

```python
from scripts.realtime_detection import CollisionDetector

detector = CollisionDetector(
    model_path='path/to/model.pth',  # 模型路径
    num_frames=16,                    # 缓冲帧数
    device='cuda'                     # 'cuda' 或 'cpu'
)
```

**参数说明**:
- `model_path` (str): 训练好的模型文件路径
- `num_frames` (int): 时序缓冲帧数，默认16
- `device` (str): 推理设备，'cuda'或'cpu'

#### 处理单帧

```python
pred, confidence, status = detector.process_frame(frame)
```

**输入**:
- `frame` (numpy.ndarray): BGR格式的图像帧

**输出**:
- `pred` (int): 预测类别 (0=正常, 1=碰撞)
- `confidence` (float): 置信度 (0.0-1.0)
- `status` (str): 状态描述

**示例**:
```python
import cv2

cap = cv2.VideoCapture(0)  # 打开摄像头
while True:
    ret, frame = cap.read()
    if not ret:
        break

    pred, confidence, status = detector.process_frame(frame)

    if pred == 1:  # 检测到碰撞
        print(f"⚠️ 警告: {status}, 置信度: {confidence:.2%}")
        # 触发报警逻辑
        trigger_alarm()

    # 显示结果
    annotated_frame = detector.draw_info(frame, pred, confidence, status)
    cv2.imshow('Detection', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

#### 检测视频文件

```python
from scripts.realtime_detection import detect_video_file

detect_video_file(
    video_path='input.mp4',
    model_path='outputs/finetune_20260310_060257/best_model.pth',
    output_path='output.mp4'  # 可选，保存标注视频
)
```

#### 实时摄像头检测

```python
from scripts.realtime_detection import detect_webcam

detect_webcam(
    model_path='outputs/finetune_20260310_060257/best_model.pth',
    camera_id=0  # 摄像头ID
)
```

### 2. 推理引擎

#### 高级推理引擎

```python
from analysis.inference import OptimizedInferenceEngine

engine = OptimizedInferenceEngine(
    model_path='path/to/model.pth',
    device='cuda',
    use_onnx=True,        # 使用ONNX加速
    quantization='int8'   # 量化: 'int8', 'fp16', None
)

# 预测单个视频
result = engine.predict_video('test.mp4')
print(result)
# {
#     'collision': True,
#     'confidence': 0.95,
#     'prediction': 1,
#     'processing_time': 5.2
# }

# 批量预测
results = engine.predict_batch(['video1.mp4', 'video2.mp4'])
```

#### 异步推理

```python
from analysis.inference import AsyncInferencePipeline

pipeline = AsyncInferencePipeline(
    model_path='path/to/model.pth',
    max_workers=4
)

# 异步提交任务
future = pipeline.submit('video.mp4')

# 获取结果
result = future.result()
```

### 3. 碰撞原因分析

#### 完整分析流程

```python
from analysis.root_cause import DecisionTreeAnalyzer
from analysis.risk_assessment import RiskModel
from analysis.report_generator import ReportGenerator

# 1. 根因分析
analyzer = DecisionTreeAnalyzer()
analysis_result = analyzer.analyze(collision_data)

# 2. 风险评估
risk_model = RiskModel()
risk_assessment = risk_model.assess_risk("EVT-001", collision_data)

# 3. 生成报告
generator = ReportGenerator()
report = generator.generate_collision_report(
    event_data={
        'event_id': 'COL-2026-001',
        'timestamp': '2026-03-10T14:30:00',
        'location': '仓库A区',
        'forklift_id': 'FK-001',
        'driver_id': 'DRV-123'
    },
    analysis_result=analysis_result,
    risk_assessment=risk_assessment,
    format='html'  # 'markdown', 'html', 'json'
)

# 保存报告
generator.save_report(report, 'collision_report.html')
```

### 4. 数据处理

#### 视频解析

```python
from analysis.data import VideoParser

parser = VideoParser(
    collision_video_dir='collision_videos/视频',
    normal_video_dir='normal_videos'
)

# 扫描所有视频
video_infos = parser.scan_all_videos()

for info in video_infos:
    print(f"视频: {info.video_path}")
    print(f"类型: {info.collision_type}")
    print(f"帧数: {info.num_frames}")
```

#### 数据集划分

```python
from analysis.data import DatasetSplitter

splitter = DatasetSplitter(
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    random_seed=42
)

train_set, val_set, test_set = splitter.split(video_infos)
```

#### 创建数据加载器

```python
from analysis.data import create_dataloaders

train_loader, val_loader, test_loader = create_dataloaders(
    train_set=train_set,
    val_set=val_set,
    test_set=test_set,
    batch_size=8,
    num_workers=4,
    num_frames=16,
    target_size=(224, 224)
)
```

### 5. 模型训练

#### 微调预训练模型

```python
from scripts.finetune_with_pretrained import finetune_model

finetune_model(
    collision_dir='collision_videos/视频',
    normal_dir='normal_videos',
    output_dir='outputs/my_training',
    num_epochs=20,
    batch_size=8,
    learning_rate=1e-4,
    device='cuda'
)
```

#### 端到端训练

```python
from analysis.train_end_to_end import EndToEndTrainer

config = {
    'collision_video_dir': 'collision_videos/视频',
    'normal_video_dir': 'normal_videos',
    'output_dir': 'outputs/end_to_end',
    'batch_size': 8,
    'num_epochs': 50
}

trainer = EndToEndTrainer(config)
report = trainer.run()
```

---

## REST API

### 启动API服务

```bash
# 启动FastAPI服务
python analysis/inference/api.py

# 服务地址: http://localhost:8000
# API文档: http://localhost:8000/docs
```

### API端点

#### 1. 健康检查

```http
GET /health
```

**响应**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda"
}
```

#### 2. 碰撞检测

```http
POST /api/v1/detect
Content-Type: multipart/form-data
```

**请求**:
```bash
curl -X POST "http://localhost:8000/api/v1/detect" \
  -F "video=@test_video.mp4"
```

**响应**:
```json
{
  "event_id": "EVT-20260310-001",
  "collision_detected": true,
  "confidence": 0.95,
  "timestamp": "2026-03-10T14:30:00Z",
  "processing_time": 5.2,
  "frames_analyzed": 450
}
```

#### 3. 原因分析

```http
POST /api/v1/analyze
Content-Type: application/json
```

**请求**:
```json
{
  "event_id": "EVT-20260310-001",
  "video_url": "https://example.com/video.mp4",
  "metadata": {
    "forklift_id": "FK-001",
    "driver_id": "DRV-123",
    "location": "仓库A区"
  }
}
```

**响应**:
```json
{
  "event_id": "EVT-20260310-001",
  "analysis": {
    "primary_cause": {
      "code": "VIS001",
      "name": "后方盲区",
      "confidence": 0.92
    },
    "contributing_causes": [
      {
        "code": "SPD001",
        "name": "超速行驶",
        "confidence": 0.78
      }
    ],
    "causal_chain": [
      "叉车超速行驶",
      "后方盲区未观察",
      "碰撞发生"
    ]
  },
  "risk_assessment": {
    "risk_level": "HIGH",
    "risk_score": 8.5,
    "estimated_loss": 50000
  }
}
```

#### 4. 获取报告

```http
GET /api/v1/report/{event_id}
```

**响应**:
```json
{
  "event_id": "EVT-20260310-001",
  "report_url": "/reports/EVT-20260310-001.html",
  "pdf_url": "/reports/EVT-20260310-001.pdf",
  "generated_at": "2026-03-10T14:35:00Z"
}
```

#### 5. 批量检测

```http
POST /api/v1/batch/detect
Content-Type: application/json
```

**请求**:
```json
{
  "videos": [
    {"id": "v1", "url": "https://example.com/video1.mp4"},
    {"id": "v2", "url": "https://example.com/video2.mp4"}
  ]
}
```

**响应**:
```json
{
  "batch_id": "BATCH-001",
  "status": "processing",
  "total": 2,
  "completed": 0
}
```

### Python客户端示例

```python
import requests

# 上传视频检测
files = {'video': open('test.mp4', 'rb')}
response = requests.post('http://localhost:8000/api/v1/detect', files=files)
result = response.json()

print(f"碰撞检测: {result['collision_detected']}")
print(f"置信度: {result['confidence']}")

# 获取详细分析
analysis_response = requests.post(
    'http://localhost:8000/api/v1/analyze',
    json={
        'event_id': result['event_id'],
        'video_url': 'path/to/video.mp4'
    }
)
analysis = analysis_response.json()
print(f"主要原因: {analysis['analysis']['primary_cause']['name']}")
```

---

## 命令行工具

### 1. 实时检测

```bash
# 检测视频文件
python scripts/realtime_detection.py \
    --model outputs/finetune_20260310_060257/best_model.pth \
    --video test_video.mp4 \
    --output result.mp4 \
    --device cuda

# 实时摄像头检测
python scripts/realtime_detection.py \
    --model outputs/finetune_20260310_060257/best_model.pth \
    --camera 0 \
    --device cuda
```

**参数**:
- `--model`: 模型文件路径 (必需)
- `--video`: 视频文件路径 (可选)
- `--output`: 输出视频路径 (可选)
- `--camera`: 摄像头ID (可选，默认0)
- `--device`: 设备 (可选，默认cuda)

### 2. 模型训练

```bash
# 微调预训练模型
python scripts/finetune_with_pretrained.py \
    --collision_dir collision_videos/视频 \
    --normal_dir normal_videos \
    --output_dir outputs/my_training \
    --epochs 20 \
    --batch_size 8 \
    --lr 1e-4

# 端到端训练
python analysis/train_end_to_end.py \
    --config config/train_config.json
```

### 3. 批量处理

```bash
# 批量检测视频
for video in collision_videos/视频/*/*.mp4; do
    python scripts/realtime_detection.py \
        --model outputs/finetune_20260310_060257/best_model.pth \
        --video "$video" \
        --output "results/$(basename "$video")"
done
```

---

## 数据格式

### 视频信息

```python
{
    'video_path': 'path/to/video.mp4',
    'collision_type': '视频1：叉车直行碰撞到人',
    'is_collision': True,
    'num_frames': 450,
    'fps': 30,
    'duration': 15.0,
    'width': 1920,
    'height': 1080
}
```

### 检测结果

```python
{
    'prediction': 1,              # 0=正常, 1=碰撞
    'confidence': 0.95,           # 置信度
    'status': '⚠️ 碰撞风险',      # 状态描述
    'processing_time': 0.016,     # 处理时间(秒)
    'frame_number': 120           # 帧编号
}
```

### 分析结果

```python
{
    'primary_cause': {
        'code': 'VIS001',
        'name': '后方盲区',
        'category': 'VISIBILITY',
        'confidence': 0.92,
        'severity_weight': 0.85
    },
    'contributing_causes': [...],
    'causal_chain': [
        '叉车超速行驶',
        '后方盲区未观察',
        '碰撞发生'
    ],
    'key_moments': [
        {'time': 2.5, 'event': '叉车加速'},
        {'time': 4.8, 'event': '进入盲区'},
        {'time': 5.2, 'event': '碰撞发生'}
    ]
}
```

### 风险评估

```python
{
    'risk_level': 'HIGH',         # CRITICAL, HIGH, MEDIUM, LOW, MINIMAL
    'risk_score': 8.5,            # 0-10
    'impact_assessment': {
        'personnel': 9.0,
        'property': 7.0,
        'operational': 6.0,
        'reputation': 5.0,
        'regulatory': 4.0
    },
    'estimated_loss': 50000,      # 预估损失(元)
    'recurrence_probability': 0.35,
    'mitigation_measures': [...]
}
```

---

## 错误处理

### 错误代码

| 代码 | 说明 | 处理方法 |
|------|------|----------|
| 1001 | 模型文件不存在 | 检查模型路径 |
| 1002 | 视频文件无法打开 | 检查视频格式和路径 |
| 1003 | GPU内存不足 | 减小batch_size或使用CPU |
| 1004 | 视频格式不支持 | 转换为MP4格式 |
| 2001 | API请求超时 | 增加超时时间 |
| 2002 | 无效的参数 | 检查参数格式 |

### 异常处理示例

```python
from scripts.realtime_detection import CollisionDetector

try:
    detector = CollisionDetector(
        model_path='path/to/model.pth',
        device='cuda'
    )
except FileNotFoundError:
    print("错误: 模型文件不存在")
except RuntimeError as e:
    if "CUDA" in str(e):
        print("错误: GPU不可用，切换到CPU模式")
        detector = CollisionDetector(
            model_path='path/to/model.pth',
            device='cpu'
        )
    else:
        raise

try:
    pred, confidence, status = detector.process_frame(frame)
except Exception as e:
    print(f"处理帧时出错: {e}")
    # 记录日志或跳过该帧
```

---

## 性能优化

### 1. 使用GPU加速

```python
# 确保使用CUDA
detector = CollisionDetector(
    model_path='model.pth',
    device='cuda'  # 而不是'cpu'
)
```

### 2. 减少缓冲帧数

```python
# 降低延迟，但可能影响准确率
detector = CollisionDetector(
    model_path='model.pth',
    num_frames=8  # 从16减少到8
)
```

### 3. 批量处理

```python
from analysis.inference import OptimizedInferenceEngine

engine = OptimizedInferenceEngine(
    model_path='model.pth',
    batch_size=16  # 批量处理
)

# 批量预测多个视频
results = engine.predict_batch([
    'video1.mp4',
    'video2.mp4',
    'video3.mp4'
])
```

### 4. 使用ONNX加速

```python
engine = OptimizedInferenceEngine(
    model_path='model.pth',
    use_onnx=True,        # 启用ONNX
    quantization='int8'   # INT8量化
)
```

### 5. 异步处理

```python
from analysis.inference import AsyncInferencePipeline

pipeline = AsyncInferencePipeline(
    model_path='model.pth',
    max_workers=4  # 4个并行worker
)

# 异步提交多个任务
futures = [pipeline.submit(f'video{i}.mp4') for i in range(10)]

# 获取结果
results = [f.result() for f in futures]
```

### 6. 缓存优化

```python
from analysis.data import create_dataloaders

# 启用视频缓存
train_loader, val_loader, test_loader = create_dataloaders(
    train_set=train_set,
    val_set=val_set,
    test_set=test_set,
    cache_videos=True  # 缓存到内存
)
```

---

## 最佳实践

### 1. 生产环境配置

```python
# 推荐配置
detector = CollisionDetector(
    model_path='outputs/finetune_20260310_060257/best_model.pth',
    num_frames=16,
    device='cuda'
)

# 设置置信度阈值
CONFIDENCE_THRESHOLD = 0.85

pred, confidence, status = detector.process_frame(frame)
if pred == 1 and confidence > CONFIDENCE_THRESHOLD:
    # 高置信度碰撞，触发报警
    trigger_alarm()
```

### 2. 错误重试机制

```python
import time

def detect_with_retry(detector, frame, max_retries=3):
    for attempt in range(max_retries):
        try:
            return detector.process_frame(frame)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(0.1)
```

### 3. 日志记录

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

pred, confidence, status = detector.process_frame(frame)
if pred == 1:
    logger.warning(f"检测到碰撞: 置信度={confidence:.2%}")
```

### 4. 性能监控

```python
import time

start_time = time.time()
pred, confidence, status = detector.process_frame(frame)
elapsed = time.time() - start_time

if elapsed > 0.1:  # 超过100ms
    logger.warning(f"处理时间过长: {elapsed:.3f}秒")
```

---

## 支持与反馈

- **文档**: `docs/`目录
- **示例代码**: `examples/`目录
- **问题反馈**: GitHub Issues
- **技术支持**: support@example.com

---

**最后更新**: 2026-03-10
**版本**: v1.0
