# 导入所有模型，方便Alembic自动检测
from .user import User, UserRole
from .forklift import Forklift
from .camera import Camera, CameraType, CameraStatus
from .video import Video, VideoStatus, VideoSource
from .collision import Collision, CollisionSeverity, CollisionReason, CollisionStatus
from .notification import Notification, NotificationChannel, NotificationStatus

__all__ = [
    "User",
    "UserRole",
    "Forklift",
    "Camera",
    "CameraType",
    "CameraStatus",
    "Video",
    "VideoStatus",
    "VideoSource",
    "Collision",
    "CollisionSeverity",
    "CollisionReason",
    "CollisionStatus",
    "Notification",
    "NotificationChannel",
    "NotificationStatus",
]
