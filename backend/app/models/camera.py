from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Enum as SQLEnum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from ..core.database import Base
import enum


class CameraType(str, enum.Enum):
    """摄像头类型"""
    HELMET = "helmet"  # 头盔摄像头
    VEHICLE = "vehicle"  # 车载摄像头


class CameraStatus(str, enum.Enum):
    """摄像头状态"""
    ONLINE = "online"
    OFFLINE = "offline"
    ERROR = "error"


class Camera(Base):
    """摄像头模型"""
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(String(100), unique=True, index=True, nullable=False)  # 摄像头唯一标识
    name = Column(String(100))
    camera_type = Column(SQLEnum(CameraType), nullable=False)

    # 关联
    forklift_id = Column(Integer, ForeignKey("forklifts.id"), nullable=False)

    # 连接信息
    rtsp_url = Column(String(500))  # RTSP流地址
    stream_url = Column(String(500))  # 其他流地址
    ip_address = Column(String(50))
    port = Column(Integer)

    # 状态
    status = Column(SQLEnum(CameraStatus), default=CameraStatus.OFFLINE)
    is_active = Column(Boolean, default=True)

    # 配置
    resolution = Column(String(20))  # 分辨率，如 "1920x1080"
    fps = Column(Integer, default=30)  # 帧率

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    last_seen_at = Column(DateTime(timezone=True))  # 最后在线时间

    # 关系
    forklift = relationship("Forklift", back_populates="cameras")
    videos = relationship("Video", back_populates="camera")

    def __repr__(self):
        return f"<Camera {self.camera_id} ({self.camera_type})>"
