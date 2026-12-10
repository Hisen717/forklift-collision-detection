# Vision Module for Forklift Collision Detection

Real-time computer vision system for detecting and analyzing forklift collisions using dual camera setup (helmet + vehicle cameras).

## Features

- **Object Detection**: YOLO v8/v9 based detection of forklifts, people, vehicles, cargo, and obstacles
- **Collision Detection**: Real-time collision detection using object tracking and motion analysis
- **Collision Classification**: ML-based classification of collision causes (blind spot, speeding, pedestrian, etc.)
- **Dual Camera Sync**: Synchronized processing of helmet and vehicle camera streams
- **REST API**: FastAPI-based inference service

## Architecture

```
vision/
├── models/              # Detection and classification models
│   ├── detector.py      # YOLO-based object detector
│   ├── collision_detector.py  # Collision detection algorithm
│   └── classifier.py    # Collision cause classifier
├── inference/           # Inference service
│   └── service.py       # Real-time inference engine
├── preprocessing/       # Video preprocessing
│   └── video_processor.py  # Video preprocessing and camera sync
├── api/                 # REST API
│   └── main.py          # FastAPI application
├── configs/             # Configuration files
│   └── model_config.yaml
└── tests/               # Unit tests
```

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Edit `configs/model_config.yaml` to configure:
- Model paths and parameters
- Detection thresholds
- Collision detection parameters
- Camera synchronization settings

## Usage

### Start API Server

```bash
cd vision
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Process Single Frame

```python
from vision import InferenceService
import cv2

# Initialize service
service = InferenceService(
    detector_config=config['detection'],
    collision_config=config['collision'],
    classifier_config=config['classification'],
    preprocessing_config=config['preprocessing']
)

# Process frame
frame = cv2.imread('frame.jpg')
result = service.process_frame(frame, timestamp=1.0)

print(f"Detections: {len(result.detections)}")
print(f"Collisions: {len(result.collisions)}")
```

### API Endpoints

- `GET /`: Health check
- `GET /health`: Detailed health status
- `GET /stats`: Service statistics
- `POST /inference/frame`: Process single frame
- `POST /inference/video`: Process video file (async)
- `POST /inference/stream/start`: Start stream processing
- `POST /inference/stream/stop`: Stop stream processing

## Model Training

### Object Detection

1. Prepare dataset with annotations
2. Train YOLO model:

```bash
yolo train data=forklift_data.yaml model=yolov8x.pt epochs=100
```

### Collision Classifier

1. Collect collision event features
2. Train classifier:

```python
from vision.models import CollisionClassifier
import torch

classifier = CollisionClassifier(input_features=128)
# Training code here
torch.save(classifier.state_dict(), 'models/weights/classifier.pt')
```

## Testing

```bash
pytest tests/ -v
```

## Performance

- Detection: ~30 FPS on GPU (NVIDIA RTX 3080)
- Collision Detection: Real-time (<10ms per frame)
- End-to-end Latency: <50ms

## Requirements

- Python 3.8+
- CUDA 11.8+ (for GPU acceleration)
- 8GB+ GPU memory recommended
- YOLO v8/v9 model weights

## License

Proprietary - Forklift Safety Systems Inc.
