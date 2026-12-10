from sqlalchemy import Column, Integer, String, Boolean, DateTime, Enum as SQLEnum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from ..core.database import Base
import enum


class UserRole(str, enum.Enum):
    """用户角色枚举"""
    ADMIN = "admin"          # 管理员
    SUPERVISOR = "supervisor"  # 主管
    DRIVER = "driver"        # 司机


class User(Base):
    """用户模型"""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    phone = Column(String(20), unique=True, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(100))

    role = Column(SQLEnum(UserRole), default=UserRole.DRIVER, nullable=False)
    is_active = Column(Boolean, default=True)
    is_verified = Column(Boolean, default=False)

    # 司机特有字段
    driver_license = Column(String(50))  # 驾驶证号
    forklift_license = Column(String(50))  # 叉车证号
    safety_score = Column(Integer, default=100)  # 安全评分

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # 关系
    collisions = relationship("Collision", back_populates="driver", foreign_keys="Collision.driver_id")
    notifications = relationship("Notification", back_populates="user")

    def __repr__(self):
        return f"<User {self.username} ({self.role})>"
