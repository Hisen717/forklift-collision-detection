"""
FastAPI Inference Service
REST API for optimized inference
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, List
import logging
import numpy as np
import cv2
import io
from pathlib import Path

from .engine import OptimizedInferenceEngine
from .batch_processor import BatchProcessor
from .async_pipeline import AsyncInferencePipeline
from .performance_monitor import PerformanceMonitor

logger = logging.getLogger(__name__)


class InferenceRequest(BaseModel):
    """Inference request model"""
    video_url: Optional[str] = None
    use_cache: bool = True
    frame_skip: int = 1


class InferenceResponse(BaseModel):
    """Inference response model"""
    results: List[Dict]
    stats: Dict
    processing_time: float


def create_inference_api(
    model_path: str,
    device: str = "cuda",
    use_onnx: bool = True,
    quantization: Optional[str] = "int8"
) -> FastAPI:
    """
    Create FastAPI inference service

    Args:
        model_path: Path to model weights
        device: Device to run inference on
        use_onnx: Use ONNX Runtime
        quantization: Quantization mode

    Returns:
        FastAPI app
    """
    app = FastAPI(
        title="Forklift Collision Detection Inference API",
        description="Optimized inference API for collision detection",
        version="1.0.0"
    )

    # Initialize inference engine
    engine = OptimizedInferenceEngine(
        model_path=model_path,
        device=device,
        use_onnx=use_onnx,
        quantization=quantization,
        cache_enabled=True
    )

    # Initialize batch processor
    batch_processor = BatchProcessor(batch_size=8, max_workers=4)

    # Initialize async pipeline
    async_pipeline = AsyncInferencePipeline(
        inference_engine=engine,
        max_queue_size=32,
        num_workers=2
    )
    async_pipeline.start()

    @app.get("/")
    async def root():
        """Root endpoint"""
        return {
            "service": "Forklift Collision Detection Inference API",
            "version": "1.0.0",
            "status": "running"
        }

    @app.get("/health")
    async def health():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "engine_stats": engine.get_stats(),
            "pipeline_stats": async_pipeline.get_stats()
        }

    @app.post("/infer/frame")
    async def infer_frame(
        file: UploadFile = File(...),
        use_cache: bool = True
    ):
        """
        Infer single frame

        Args:
            file: Image file
            use_cache: Use cached results

        Returns:
            Inference results
        """
        import time
        start_time = time.time()

        try:
            # Read image
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                raise HTTPException(status_code=400, detail="Invalid image file")

            # Run inference
            result = engine.infer(frame, timestamp=time.time(), use_cache=use_cache)

            processing_time = time.time() - start_time

            return JSONResponse({
                "result": result,
                "processing_time": processing_time
            })

        except Exception as e:
            logger.error(f"Frame inference failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/infer/video")
    async def infer_video(
        file: UploadFile = File(...),
        frame_skip: int = 1
    ):
        """
        Infer video

        Args:
            file: Video file
            frame_skip: Process every Nth frame

        Returns:
            Inference results
        """
        import time
        import tempfile
        start_time = time.time()

        try:
            # Save uploaded file to temp location
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                contents = await file.read()
                tmp_file.write(contents)
                tmp_path = tmp_file.name

            # Process video
            results = batch_processor.process_video(
                video_path=tmp_path,
                inference_fn=lambda f, t: engine.infer(f, t),
                frame_skip=frame_skip
            )

            # Clean up
            Path(tmp_path).unlink()

            processing_time = time.time() - start_time

            return JSONResponse({
                "results": results,
                "num_frames": len(results),
                "processing_time": processing_time,
                "stats": engine.get_stats()
            })

        except Exception as e:
            logger.error(f"Video inference failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/stats")
    async def get_stats():
        """Get performance statistics"""
        return {
            "engine_stats": engine.get_stats(),
            "pipeline_stats": async_pipeline.get_stats()
        }

    @app.post("/cache/clear")
    async def clear_cache():
        """Clear inference cache"""
        engine.clear_cache()
        return {"status": "cache cleared"}

    @app.on_event("shutdown")
    async def shutdown_event():
        """Shutdown event handler"""
        async_pipeline.stop()
        logger.info("Inference API shutdown")

    return app


def run_api(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    device: str = "cuda",
    use_onnx: bool = True,
    quantization: Optional[str] = "int8"
):
    """
    Run inference API server

    Args:
        model_path: Path to model weights
        host: Host address
        port: Port number
        device: Device to run inference on
        use_onnx: Use ONNX Runtime
        quantization: Quantization mode
    """
    import uvicorn

    app = create_inference_api(
        model_path=model_path,
        device=device,
        use_onnx=use_onnx,
        quantization=quantization
    )

    logger.info(f"Starting inference API on {host}:{port}")

    uvicorn.run(app, host=host, port=port)
