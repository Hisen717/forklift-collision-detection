from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """应用配置"""

    # 应用基础配置
    APP_NAME: str = "叉车碰撞检测系统"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # 数据库配置
    DATABASE_URL: str = "postgresql://forklift_user:forklift_pass@localhost:5432/forklift_db"

    # Redis配置
    REDIS_URL: str = "redis://localhost:6379/0"

    # JWT配置
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # MinIO/S3配置
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin123"
    MINIO_SECURE: bool = False
    MINIO_BUCKET_NAME: str = "forklift-videos"

    # 视频处理配置
    MAX_VIDEO_SIZE_MB: int = 500
    SUPPORTED_VIDEO_FORMATS: list = [".mp4", ".avi", ".mov", ".mkv"]
    VIDEO_UPLOAD_DIR: str = "/app/uploads"

    # AI模型配置
    AI_MODE: str = "mock"  # mock/real - 控制AI服务模式
    YOLO_MODEL_PATH: str = "vision/models/weights/yolov8x.pt"
    YOLO_MODEL_SIZE: str = "x"  # n/s/m/l/x - 模型大小
    DETECTION_CONFIDENCE_THRESHOLD: float = 0.5
    IOU_THRESHOLD: float = 0.45
    COLLISION_DETECTION_THRESHOLD: float = 0.7
    COLLISION_DISTANCE_THRESHOLD: float = 1.5  # 米
    COLLISION_VELOCITY_THRESHOLD: float = 0.5  # m/s

    # AI性能配置
    AI_BATCH_SIZE: int = 4
    AI_NUM_WORKERS: int = 4
    AI_MAX_VIDEO_RESOLUTION: str = "1920x1080"
    AI_FRAME_SKIP: int = 1  # 每N帧分析一次（1=不跳帧）
    AI_USE_GPU: bool = True
    AI_GPU_DEVICE: int = 0
    AI_USE_TENSORRT: bool = False
    AI_USE_ONNX: bool = True

    # AI降级策略
    AI_FALLBACK_TO_MOCK: bool = True  # 模型加载失败时降级到Mock
    AI_MAX_RETRY: int = 3
    AI_TIMEOUT_SECONDS: int = 300  # 视频分析超时时间

    # 通知配置
    SMS_API_KEY: Optional[str] = None
    SMS_API_URL: Optional[str] = None

    WECHAT_WEBHOOK: Optional[str] = None
    DINGTALK_WEBHOOK: Optional[str] = None

    EMAIL_SMTP_HOST: Optional[str] = None
    EMAIL_SMTP_PORT: int = 587
    EMAIL_USERNAME: Optional[str] = None
    EMAIL_PASSWORD: Optional[str] = None
    EMAIL_FROM: Optional[str] = None

    # CORS配置
    CORS_ORIGINS: list = [
        "http://localhost:3000",
        "http://localhost:80",
        "http://127.0.0.1:3000",
    ]

    # Celery配置
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
