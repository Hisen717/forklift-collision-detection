"""
REST API for Vision Inference Service
Provides endpoints for video processing and collision detection
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
import numpy as np
import cv2
import logging
from datetime import datetime
import yaml

from ..inference import InferenceService
from ..models import Detection, CollisionEvent

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Forklift Collision Detection Vision API",
    description="Real-time video analysis and collision detection API",
    version="1.0.0"
)

# Global inference service
inference_service: Optional[InferenceService] = None


# Request/Response Models
class DetectionResponse(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]
    center: List[float]
    area: float
    timestamp: float


class CollisionResponse(BaseModel):
    collision_id: str
    timestamp: float
    object1_id: str
    object2_id: str
    object1_class: str
    object2_class: str
    distance: float
    relative_velocity: float
    collision_point: List[float]
    severity: str
    confidence: float


class ClassificationResponse(BaseModel):
    collision_id: str
    primary_cause: str
    confidence: float
    all_causes: Dict[str, float]
    contributing_factors: List[str]


class InferenceResponse(BaseModel):
    timestamp: float
    frame_id: str
    detections: List[DetectionResponse]
    collisions: List[CollisionResponse]
    classifications: List[ClassificationResponse]
    processing_time: float


class HealthResponse(BaseModel):
    status: str
    service_running: bool
    timestamp: str


class StatsResponse(BaseModel):
    running: bool
    input_queue_size: int
    output_queue_size: int
    active_tracks: int
    total_collisions: int


# Startup/Shutdown Events
@app.on_event("startup")
async def startup_event():
    """Initialize inference service on startup"""
    global inference_service

    try:
        # Load configuration
        with open('configs/model_config.yaml', 'r') as f:
            config = yaml.safe_load(f)

        # Initialize service
        inference_service = InferenceService(
            detector_config=config['detection'],
            collision_config=config['collision'],
            classifier_config=config['classification'],
            preprocessing_config=config['preprocessing']
        )

        inference_service.start()
        logger.info("Vision API started successfully")

    except Exception as e:
        logger.error(f"Failed to start vision API: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    global inference_service

    if inference_service:
        inference_service.stop()
        logger.info("Vision API stopped")


# API Endpoints
@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        service_running=inference_service is not None and inference_service.running,
        timestamp=datetime.utcnow().isoformat()
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check"""
    if not inference_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    return HealthResponse(
        status="healthy" if inference_service.running else "unhealthy",
        service_running=inference_service.running,
        timestamp=datetime.utcnow().isoformat()
    )


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get service statistics"""
    if not inference_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    stats = inference_service.get_stats()
    return StatsResponse(**stats)


@app.post("/inference/frame", response_model=InferenceResponse)
async def process_frame(
    file: UploadFile = File(...),
    timestamp: Optional[float] = None,
    camera_id: str = "helmet_cam"
):
    """
    Process a single video frame

    Args:
        file: Image file (JPEG, PNG)
        timestamp: Frame timestamp (optional)
        camera_id: Camera identifier

    Returns:
        Inference result with detections and collisions
    """
    if not inference_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        # Read image file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Use current time if timestamp not provided
        if timestamp is None:
            timestamp = datetime.utcnow().timestamp()

        # Process frame
        result = inference_service.process_frame(
            frame=frame,
            timestamp=timestamp,
            camera_id=camera_id
        )

        if result is None:
            raise HTTPException(status_code=500, detail="Processing failed")

        # Convert to response format
        return _convert_inference_result(result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Frame processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/inference/video")
async def process_video(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Process a video file (async)

    Args:
        file: Video file (MP4, AVI, etc.)

    Returns:
        Job ID for tracking processing status
    """
    if not inference_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # TODO: Implement async video processing
    # For now, return not implemented
    raise HTTPException(status_code=501, detail="Video processing not yet implemented")


@app.post("/inference/stream/start")
async def start_stream(camera_id: str = "helmet_cam"):
    """
    Start processing a video stream

    Args:
        camera_id: Camera identifier

    Returns:
        Stream session ID
    """
    # TODO: Implement stream processing
    raise HTTPException(status_code=501, detail="Stream processing not yet implemented")


@app.post("/inference/stream/stop")
async def stop_stream(session_id: str):
    """
    Stop processing a video stream

    Args:
        session_id: Stream session ID
    """
    # TODO: Implement stream stop
    raise HTTPException(status_code=501, detail="Stream processing not yet implemented")


# Helper Functions
def _convert_inference_result(result) -> InferenceResponse:
    """Convert internal result to API response"""
    detections = [
        DetectionResponse(
            class_id=d.class_id,
            class_name=d.class_name,
            confidence=d.confidence,
            bbox=list(d.bbox),
            center=list(d.center),
            area=d.area,
            timestamp=d.timestamp
        )
        for d in result.detections
    ]

    collisions = [
        CollisionResponse(
            collision_id=c.collision_id,
            timestamp=c.timestamp,
            object1_id=c.object1_id,
            object2_id=c.object2_id,
            object1_class=c.object1_class,
            object2_class=c.object2_class,
            distance=c.distance,
            relative_velocity=c.relative_velocity,
            collision_point=list(c.collision_point),
            severity=c.severity,
            confidence=c.confidence
        )
        for c in result.collisions
    ]

    classifications = [
        ClassificationResponse(
            collision_id=cls.collision_id,
            primary_cause=cls.primary_cause,
            confidence=cls.confidence,
            all_causes=cls.all_causes,
            contributing_factors=cls.contributing_factors
        )
        for cls in result.classifications
    ]

    return InferenceResponse(
        timestamp=result.timestamp,
        frame_id=result.frame_id,
        detections=detections,
        collisions=collisions,
        classifications=classifications,
        processing_time=result.processing_time
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
