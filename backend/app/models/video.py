from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Float, Enum as SQLEnum, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from ..core.database import Base
import enum


class VideoStatus(str, enum.Enum):
    """视频状态"""
    UPLOADING = "uploading"  # 上传中
    PROCESSING = "processing"  # 处理中
    COMPLETED = "completed"  # 已完成
    FAILED = "failed"  # 失败


class VideoSource(str, enum.Enum):
    """视频来源"""
    UPLOAD = "upload"  # 文件上传
    STREAM = "stream"  # 实时流录制


class Video(Base):
    """视频模型"""
    __tablename__ = "videos"

    id = Column(Integer, primary_key=True, index=True)

    # 基本信息
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255))
    file_size = Column(Integer)  # 文件大小（字节）
    duration = Column(Float)  # 时长（秒）

    # 存储信息
    storage_path = Column(String(500), nullable=False)  # MinIO/S3路径
    thumbnail_path = Column(String(500))  # 缩略图路径

    # 视频属性
    resolution = Column(String(20))  # 分辨率
    fps = Column(Integer)  # 帧率
    codec = Column(String(50))  # 编码格式

    # 来源信息
    source = Column(SQLEnum(VideoSource), default=VideoSource.UPLOAD)
    camera_id = Column(Integer, ForeignKey("cameras.id"))

    # 状态
    status = Column(SQLEnum(VideoStatus), default=VideoStatus.UPLOADING)
    error_message = Column(Text)

    # AI分析结果
    has_collision = Column(Integer, default=0)  # 是否检测到碰撞
    collision_count = Column(Integer, default=0)  # 碰撞次数
    analysis_completed = Column(Integer, default=0)  # 是否完成分析

    # 时间戳
    recorded_at = Column(DateTime(timezone=True))  # 录制时间
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now())
    processed_at = Column(DateTime(timezone=True))

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # 关系
    camera = relationship("Camera", back_populates="videos")
    collisions = relationship("Collision", back_populates="video")

    def __repr__(self):
        return f"<Video {self.filename}>"
