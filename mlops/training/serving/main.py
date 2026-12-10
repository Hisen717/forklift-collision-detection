"""
模型推理服务 - FastAPI实现
"""
import os
import time
from typing import List, Optional
from datetime import datetime
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import mlflow
from ultralytics import YOLO
from prometheus_client import make_asgi_app
import sys
sys.path.append('..')
from monitoring.model_monitor import ModelMonitor, PredictionMetrics


# 初始化FastAPI应用
app = FastAPI(
    title="叉车碰撞检测推理服务",
    description="基于YOLOv8的叉车碰撞检测模型推理API",
    version="1.0.0"
)

# 添加Prometheus指标端点
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# 全局变量
model = None
monitor = None
model_version = "unknown"


class DetectionResult(BaseModel):
    """检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]


class PredictionResponse(BaseModel):
    """预测响应"""
    detections: List[DetectionResult]
    inference_time: float
    image_size: List[int]
    model_version: str
    timestamp: str


@app.on_event("startup")
async def startup_event():
    """启动时加载模型"""
    global model, monitor, model_version

    # 初始化监控
    monitor = ModelMonitor(model_name="forklift_detector")

    # 加载模型
    model_path = os.getenv("MODEL_PATH", "/models/production/best.pt")
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

    try:
        # 尝试从MLflow加载
        mlflow.set_tracking_uri(mlflow_uri)
        model_uri = "models:/forklift_detector/Production"
        model = mlflow.pytorch.load_model(model_uri)
        model_version = "production"
    except Exception as e:
        print(f"从MLflow加载模型失败: {e}")
        # 回退到本地模型
        if os.path.exists(model_path):
            model = YOLO(model_path)
            model_version = "local"
        else:
            raise RuntimeError(f"无法加载模型: {model_path}")

    print(f"模型已加载: {model_version}")


@app.get("/health")
async def health_check():
    """健康检查"""
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    return {"status": "healthy", "model_version": model_version}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...), conf_threshold: float = 0.5):
    """
    预测接口

    Args:
        file: 上传的图像文件
        conf_threshold: 置信度阈值
    """
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    try:
        # 读取图像
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        import cv2
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="无效的图像文件")

        # 推理
        start_time = time.time()
        results = model.predict(image, conf=conf_threshold, verbose=False)
        inference_time = time.time() - start_time

        # 解析结果
        detections = []
        confidences = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].tolist()

                class_names = ['叉车', '人员', '障碍物', '货物', '碰撞区域']
                class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"

                detections.append(DetectionResult(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=bbox
                ))
                confidences.append(confidence)

        # 记录监控指标
        avg_confidence = np.mean(confidences) if confidences else 0.0
        metrics = PredictionMetrics(
            timestamp=datetime.now().isoformat(),
            inference_time=inference_time,
            confidence=avg_confidence,
            num_detections=len(detections),
            image_size=image.shape[:2],
            model_version=model_version
        )
        monitor.log_prediction(metrics)

        return PredictionResponse(
            detections=detections,
            inference_time=inference_time,
            image_size=list(image.shape[:2]),
            model_version=model_version,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败: {str(e)}")


@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...), conf_threshold: float = 0.5):
    """
    批量预测接口

    Args:
        files: 多个图像文件
        conf_threshold: 置信度阈值
    """
    results = []
    for file in files:
        try:
            result = await predict(file, conf_threshold)
            results.append({
                "filename": file.filename,
                "result": result.dict()
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })

    return {"results": results}


@app.get("/stats")
async def get_statistics():
    """获取模型统计信息"""
    if monitor is None:
        raise HTTPException(status_code=503, detail="监控未初始化")

    stats = monitor.get_statistics()
    return JSONResponse(content=stats)


@app.get("/model/info")
async def get_model_info():
    """获取模型信息"""
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    return {
        "model_version": model_version,
        "model_type": "YOLOv8",
        "classes": ['叉车', '人员', '障碍物', '货物', '碰撞区域'],
        "input_size": [640, 640]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
