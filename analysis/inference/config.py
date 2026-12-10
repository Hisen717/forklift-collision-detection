"""
Configuration for Inference Engine
"""

from typing import Optional
from pydantic import BaseModel


class InferenceConfig(BaseModel):
    """Inference engine configuration"""

    # Model settings
    model_path: str
    device: str = "cuda"

    # Optimization settings
    use_onnx: bool = True
    use_tensorrt: bool = False
    quantization: Optional[str] = "int8"  # None, "int8", "fp16"

    # Batch settings
    batch_size: int = 8
    max_workers: int = 4

    # Cache settings
    cache_enabled: bool = True
    max_feature_cache_size: int = 1000
    max_result_cache_size: int = 500
    cache_ttl: float = 60.0

    # Pipeline settings
    max_queue_size: int = 32
    num_pipeline_workers: int = 2

    # Performance settings
    input_size: tuple = (640, 640)
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000


# Default configurations
DEFAULT_GPU_CONFIG = InferenceConfig(
    model_path="models/best.pt",
    device="cuda",
    use_onnx=True,
    use_tensorrt=False,
    quantization="int8",
    batch_size=8,
    cache_enabled=True
)

DEFAULT_CPU_CONFIG = InferenceConfig(
    model_path="models/best.pt",
    device="cpu",
    use_onnx=True,
    use_tensorrt=False,
    quantization="int8",
    batch_size=4,
    cache_enabled=True
)

HIGH_PERFORMANCE_CONFIG = InferenceConfig(
    model_path="models/best.pt",
    device="cuda",
    use_onnx=True,
    use_tensorrt=True,
    quantization="int8",
    batch_size=16,
    cache_enabled=True,
    max_workers=8,
    num_pipeline_workers=4
)
