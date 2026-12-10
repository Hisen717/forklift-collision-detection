from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Boolean, Enum as SQLEnum, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from ..core.database import Base
import enum


class NotificationChannel(str, enum.Enum):
    """通知渠道"""
    SMS = "sms"  # 短信
    EMAIL = "email"  # 邮件
    WECHAT = "wechat"  # 企业微信
    DINGTALK = "dingtalk"  # 钉钉
    WEB = "web"  # Web推送
    VOICE = "voice"  # 语音播报


class NotificationStatus(str, enum.Enum):
    """通知状态"""
    PENDING = "pending"  # 待发送
    SENT = "sent"  # 已发送
    FAILED = "failed"  # 发送失败
    READ = "read"  # 已读


class Notification(Base):
    """通知模型"""
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True, index=True)

    # 接收人
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    # 关联碰撞事件
    collision_id = Column(Integer, ForeignKey("collisions.id"))

    # 通知内容
    title = Column(String(200), nullable=False)
    message = Column(Text, nullable=False)
    channel = Column(SQLEnum(NotificationChannel), nullable=False)

    # 状态
    status = Column(SQLEnum(NotificationStatus), default=NotificationStatus.PENDING)
    is_read = Column(Boolean, default=False)

    # 发送信息
    sent_at = Column(DateTime(timezone=True))
    read_at = Column(DateTime(timezone=True))
    error_message = Column(Text)

    # 重试信息
    retry_count = Column(Integer, default=0)
    max_retries = Column(Integer, default=3)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # 关系
    user = relationship("User", back_populates="notifications")
    collision = relationship("Collision", back_populates="notifications")

    def __repr__(self):
        return f"<Notification {self.id} - {self.channel} to User {self.user_id}>"
