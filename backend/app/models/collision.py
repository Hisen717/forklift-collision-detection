from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Float, Enum as SQLEnum, Text, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from ..core.database import Base
import enum


class CollisionSeverity(str, enum.Enum):
    """碰撞严重程度"""
    LOW = "low"  # 轻微
    MEDIUM = "medium"  # 中等
    HIGH = "high"  # 严重
    CRITICAL = "critical"  # 极严重


class CollisionReason(str, enum.Enum):
    """碰撞原因"""
    BLIND_SPOT = "blind_spot"  # 盲区
    SPEEDING = "speeding"  # 超速
    PEDESTRIAN_SUDDEN = "pedestrian_sudden"  # 行人突然出现
    CARGO_DROP = "cargo_drop"  # 货物掉落
    VISION_BLOCKED = "vision_blocked"  # 视线遮挡
    DISTRACTION = "distraction"  # 分心驾驶
    EQUIPMENT_FAILURE = "equipment_failure"  # 设备故障
    OTHER = "other"  # 其他


class CollisionStatus(str, enum.Enum):
    """碰撞事件状态"""
    DETECTED = "detected"  # 已检测
    CONFIRMED = "confirmed"  # 已确认
    INVESTIGATING = "investigating"  # 调查中
    RESOLVED = "resolved"  # 已解决
    FALSE_ALARM = "false_alarm"  # 误报


class Collision(Base):
    """碰撞事件模型"""
    __tablename__ = "collisions"

    id = Column(Integer, primary_key=True, index=True)

    # 关联信息
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    forklift_id = Column(Integer, ForeignKey("forklifts.id"), nullable=False)
    driver_id = Column(Integer, ForeignKey("users.id"))

    # 碰撞信息
    severity = Column(SQLEnum(CollisionSeverity), default=CollisionSeverity.MEDIUM)
    reason = Column(SQLEnum(CollisionReason))
    status = Column(SQLEnum(CollisionStatus), default=CollisionStatus.DETECTED)

    # 时间和位置
    collision_time = Column(DateTime(timezone=True), nullable=False)
    video_timestamp = Column(Float)  # 视频中的时间戳（秒）
    location = Column(String(200))
    latitude = Column(Float)
    longitude = Column(Float)

    # AI分析结果
    confidence_score = Column(Float)  # 置信度
    detection_details = Column(JSON)  # 检测详情（JSON格式）

    # 描述和备注
    description = Column(Text)  # 事件描述
    notes = Column(Text)  # 备注
    resolution_notes = Column(Text)  # 解决方案备注

    # 影响
    injuries = Column(Integer, default=0)  # 受伤人数
    property_damage = Column(Float)  # 财产损失（元）

    # 处理信息
    reviewed_by = Column(Integer, ForeignKey("users.id"))  # 审核人
    reviewed_at = Column(DateTime(timezone=True))  # 审核时间

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # 关系
    video = relationship("Video", back_populates="collisions")
    forklift = relationship("Forklift", back_populates="collisions")
    driver = relationship("User", back_populates="collisions", foreign_keys=[driver_id])
    notifications = relationship("Notification", back_populates="collision")

    def __repr__(self):
        return f"<Collision {self.id} - {self.severity} at {self.collision_time}>"
