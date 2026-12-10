from sqlalchemy import Column, Integer, String, Boolean, DateTime, Float
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from ..core.database import Base


class Forklift(Base):
    """叉车模型"""
    __tablename__ = "forklifts"

    id = Column(Integer, primary_key=True, index=True)
    license_plate = Column(String(50), unique=True, index=True, nullable=False)  # 车牌号
    model = Column(String(100))  # 型号
    manufacturer = Column(String(100))  # 制造商
    year = Column(Integer)  # 生产年份

    # 状态
    is_active = Column(Boolean, default=True)
    is_online = Column(Boolean, default=False)  # 是否在线

    # 位置信息
    current_location = Column(String(200))  # 当前位置
    latitude = Column(Float)
    longitude = Column(Float)

    # 统计信息
    total_collisions = Column(Integer, default=0)
    total_working_hours = Column(Float, default=0.0)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # 关系
    cameras = relationship("Camera", back_populates="forklift")
    collisions = relationship("Collision", back_populates="forklift")

    def __repr__(self):
        return f"<Forklift {self.license_plate}>"
