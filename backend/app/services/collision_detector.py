"""碰撞检测服务 - 实时帧分析"""
from celery import Task
import json
import logging
from datetime import datetime
import redis
import base64
from io import BytesIO

from .celery_app import celery_app
from ..core.config import settings
from ..core.database import SessionLocal
from ..models.collision import Collision

logger = logging.getLogger(__name__)


class FrameAnalysisTask(Task):
    """实时帧分析任务基类"""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """任务失败处理"""
        logger.error(f"实时帧分析失败: task_id={task_id}, error={exc}")


@celery_app.task(
    bind=True,
    base=FrameAnalysisTask,
    max_retries=1,
    default_retry_delay=5,
    queue='realtime_analysis',
    priority=10
)
def analyze_frame_task(self, frame_data: str, camera_id: int, timestamp: str) -> dict:
    """
    实时帧分析任务（最高优先级）

    Args:
        frame_data: Base64编码的图像数据
        camera_id: 摄像头ID
        timestamp: 时间戳

    Returns:
        分析结果
    """
    try:
        logger.info(f"开始实时帧分析: camera_id={camera_id}, timestamp={timestamp}")

        # 1. 解码图像数据
        image_bytes = base64.b64decode(frame_data)
        # image = Image.open(BytesIO(image_bytes))

        # 2. 调用AI模型进行实时检测
        # TODO: 与cv-expert协作实现真实的AI调用
        # from .ai_service import detect_objects_realtime
        # detection_result = detect_objects_realtime(image)

        # Mock检测结果
        detection_result = mock_realtime_detection(camera_id)

        # 3. 如果检测到高风险碰撞，立即创建告警
        if detection_result['collision_risk'] > 0.8:
            logger.warning(f"检测到高风险碰撞: camera_id={camera_id}, risk={detection_result['collision_risk']}")

            # 发布实时告警事件
            redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)
            redis_client.publish(
                'events:collision:realtime_alert',
                json.dumps({
                    'camera_id': camera_id,
                    'collision_risk': detection_result['collision_risk'],
                    'detections': detection_result['detections'],
                    'timestamp': timestamp,
                    'alert_time': datetime.now().isoformat()
                })
            )

            # 通过WebSocket立即推送告警
            from .websocket_service import websocket_manager
            import asyncio
            asyncio.create_task(
                websocket_manager.notify_system_alert({
                    'type': 'realtime_collision_risk',
                    'camera_id': camera_id,
                    'risk_level': 'high',
                    'message': detection_result.get('warning', '检测到潜在碰撞风险')
                })
            )

        return detection_result

    except Exception as exc:
        logger.error(f"实时帧分析异常: camera_id={camera_id}, error={exc}")
        # 实时分析失败不重试，避免延迟
        raise


def mock_realtime_detection(camera_id: int) -> dict:
    """
    Mock实时检测结果

    Args:
        camera_id: 摄像头ID

    Returns:
        检测结果
    """
    import random

    has_forklift = random.choice([True, False])
    has_person = random.choice([True, False])

    detections = []
    if has_forklift:
        detections.append({
            'class': 'forklift',
            'confidence': random.uniform(0.85, 0.98),
            'bbox': [100, 200, 150, 200]
        })

    if has_person:
        detections.append({
            'class': 'person',
            'confidence': random.uniform(0.80, 0.95),
            'bbox': [300, 250, 80, 180]
        })

    # 计算碰撞风险
    collision_risk = 0.0
    warning = None

    if has_forklift and has_person:
        # 如果同时检测到叉车和行人，计算碰撞风险
        collision_risk = random.uniform(0.3, 0.9)
        if collision_risk > 0.8:
            warning = "高风险：检测到叉车与行人距离过近"
        elif collision_risk > 0.5:
            warning = "中风险：检测到潜在碰撞风险"

    return {
        'detections': detections,
        'collision_risk': collision_risk,
        'warning': warning,
        'camera_id': camera_id,
        'analyzed_at': datetime.now().isoformat()
    }


@celery_app.task(queue='realtime_analysis', priority=9)
def process_collision_alert(alert_data: dict) -> None:
    """
    处理碰撞告警

    Args:
        alert_data: 告警数据
    """
    db = SessionLocal()

    try:
        # 创建碰撞记录
        collision = Collision(
            camera_id=alert_data['camera_id'],
            collision_type='realtime_alert',
            severity_score=alert_data['collision_risk'],
            confidence_score=alert_data['collision_risk'],
            detected_at=datetime.now(),
            description=alert_data.get('warning', '实时检测到碰撞风险'),
            is_acknowledged=False
        )

        db.add(collision)
        db.commit()
        db.refresh(collision)

        logger.info(f"创建实时碰撞告警记录: collision_id={collision.id}")

        # 发送紧急通知
        from .notification_service import send_notification_task
        send_notification_task.apply_async(
            args=[collision.id],
            priority=10  # 最高优先级
        )

    finally:
        db.close()
