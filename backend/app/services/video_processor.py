"""视频处理服务 - Celery任务"""
from celery import Task
from sqlalchemy.orm import Session
from typing import Optional
import json
import logging
from datetime import datetime
import redis

from .celery_app import celery_app
from ..core.config import settings
from ..core.database import SessionLocal
from ..models.video import Video, VideoStatus
from ..models.collision import Collision
from .storage_service import storage_service

logger = logging.getLogger(__name__)


class VideoAnalysisTask(Task):
    """视频分析任务基类"""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """任务失败处理"""
        video_id = args[0] if args else None
        if video_id:
            db = SessionLocal()
            try:
                video = db.query(Video).filter(Video.id == video_id).first()
                if video:
                    video.status = VideoStatus.FAILED
                    video.error_message = str(exc)
                    db.commit()
                    logger.error(f"视频分析失败: video_id={video_id}, error={exc}")
            finally:
                db.close()

    def on_success(self, retval, task_id, args, kwargs):
        """任务成功处理"""
        video_id = args[0] if args else None
        logger.info(f"视频分析成功: video_id={video_id}, task_id={task_id}")


@celery_app.task(
    bind=True,
    base=VideoAnalysisTask,
    max_retries=3,
    default_retry_delay=60,
    queue='video_analysis',
    priority=9
)
def analyze_video_task(self, video_id: int) -> dict:
    """
    视频分析任务

    Args:
        video_id: 视频ID

    Returns:
        分析结果字典
    """
    db = SessionLocal()
    redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)

    try:
        # 1. 获取视频信息
        video = db.query(Video).filter(Video.id == video_id).first()
        if not video:
            raise ValueError(f"视频不存在: video_id={video_id}")

        logger.info(f"开始分析视频: video_id={video_id}, filename={video.filename}")

        # 2. 使用分布式锁防止重复处理
        lock_key = f'lock:video:analysis:{video_id}'
        lock = redis_client.lock(lock_key, timeout=300, blocking=False)

        if not lock.acquire(blocking=False):
            raise Exception(f"视频正在处理中: video_id={video_id}")

        try:
            # 3. 更新状态为processing
            video.status = VideoStatus.PROCESSING
            db.commit()

            # 4. 下载视频（从MinIO）
            logger.info(f"从MinIO下载视频: {video.storage_path}")
            # video_data = await storage_service.get_file(video.storage_path)
            # 实际部署时需要下载到本地临时文件

            # 5. 调用AI分析服务
            # TODO: 与cv-expert协作实现真实的AI调用
            # 目前使用Mock数据
            analysis_result = mock_ai_analysis(video_id, video.filename)

            # 实际调用示例：
            # from ._service import analyze_video
            # analysis_result = analyze_video(video_path)

            # 6. 保存分析结果到视频记录
            video.has_collision = analysis_result['has_collision']
            video.collision_count = analysis_result['collision_count']
            video.analysis_completed = 1
            video.status = VideoStatus.COMPLETED
            video.processed_at = datetime.now()
            db.commit()

            logger.info(f"视频分析完成: video_id={video_id}, has_collision={analysis_result['has_collision']}")

            # 7. 发布事件到Redis Pub/Sub
            redis_client.publish(
                'events:video:processed',
                json.dumps({
                    'video_id': video_id,
                    'status': 'completed',
                    'has_collision': analysis_result['has_collision'],
                    'collision_count': analysis_result['collision_count'],
                    'timestamp': datetime.now().isoformat()
                })
            )

            # 8. 如果检测到碰撞，创建Collision记录并发送通知
            if analysis_result['has_collision'] and analysis_result['collisions']:
                for collision_data in analysis_result['collisions']:
                    # 创建碰撞记录
                    collision = create_collision_record(db, video_id, collision_data)

                    # 发布碰撞检测事件
                    redis_client.publish(
                        'events:collision:detected',
                        json.dumps({
                            'collision_id': collision.id,
                            'video_id': video_id,
                            'severity': collision_data.get('severity', 'medium'),
                            'camera_id': video.camera_id,
                            'timestamp': datetime.now().isoformat()
                        })
                    )

                    # 发送通知任务
                    from .notification_service import send_notification_task
                    send_notification_task.delay(collision.id)

                    logger.info(f"创建碰撞记录: collision_id={collision.id}")

            # 9. 通过WebSocket推送视频处理完成消息
            from .websocket_service import websocket_manager
            import asyncio
            asyncio.create_task(
                websocket_manager.notify_video_processed({
                    'video_id': video_id,
                    'filename': video.filename,
                    'has_collision': analysis_result['has_collision'],
                    'collision_count': analysis_result['collision_count']
                })
            )

            return analysis_result

        finally:
            # 释放分布式锁
            lock.release()

    except Exception as exc:
        logger.error(f"视频分析异常: video_id={video_id}, error={exc}")

        # 指数退避重试
        if self.request.retries < self.max_retries:
            retry_delay = 60 * (2 ** self.request.retries)
            logger.info(f"任务将在{retry_delay}秒后重试: video_id={video_id}")
            raise self.retry(exc=exc, countdown=retry_delay)
        else:
            raise

    finally:
        db.close()


def create_collision_record(db: Session, video_id: int, collision_data: dict) -> Collision:
    """
    创建碰撞记录

    Args:
        db: 数据库会话
        video_id: 视频ID
        collision_data: 碰撞数据

    Returns:
        Collision对象
    """
    video = db.query(Video).filter(Video.id == video_id).first()

    collision = Collision(
        video_id=video_id,
        camera_id=video.camera_id if video else None,
        collision_type=collision_data.get('reason', 'unknown'),
        severity_score=collision_data.get('severity_score', 0.5),
        confidence_score=collision_data.get('confidence', 0.0),
        frame_number=collision_data.get('frame_number', 0),
        timestamp_in_video=collision_data.get('timestamp', 0.0),
        detected_at=datetime.now(),
        bbox_data=collision_data.get('bounding_boxes', []),
        description=collision_data.get('description', ''),
        is_acknowledged=False
    )

    db.add(collision)
    db.commit()
    db.refresh(collision)

    return collision


def mock_ai_analysis(video_id: int, filename: str) -> dict:
    """
    Mock AI分析结果（用于测试）

    实际部署时需要替换为真实的AI服务调用

    Args:
        video_id: 视频ID
        filename: 文件名

    Returns:
        分析结果
    """
    # 模拟分析结果
    import random

    has_collision = random.choice([True, False])
    collision_count = random.randint(0, 3) if has_collision else 0

    collisions = []
    if has_collision:
        for i in range(collision_count):
            collisions.append({
                'timestamp': random.uniform(5.0, 60.0),
                'frame_number': random.randint(100, 1800),
                'severity': random.choice(['low', 'medium', 'high']),
                'severity_score': random.uniform(0.5, 1.0),
                'confidence': random.uniform(0.7, 0.95),
                'reason': random.choice(['blind_spot', 'speeding', 'distraction', 'equipment_failure']),
                'description': '检测到叉车与行人/物体发生碰撞',
                'bounding_boxes': [
                    {
                        'class': 'forklift',
                        'confidence': 0.92,
                        'bbox': [100, 200, 150, 200]
                    },
                    {
                        'class': 'person',
                        'confidence': 0.88,
                        'bbox': [300, 250, 80, 180]
                    }
                ]
            })

    return {
        'video_id': video_id,
        'filename': filename,
        'has_collision': has_collision,
        'collision_count': collision_count,
        'collisions': collisions,
        'processing_time': random.uniform(10.0, 60.0),
        'analyzed_at': datetime.now().isoformat()
    }


@celery_app.task(queue='video_analysis', priority=8)
def extract_video_metadata(video_id: int) -> dict:
    """
    提取视频元数据

    Args:
        video_id: 视频ID

    Returns:
        元数据字典
    """
    db = SessionLocal()

    try:
        video = db.query(Video).filter(Video.id == video_id).first()
        if not video:
            raise ValueError(f"视频不存在: video_id={video_id}")

        # TODO: 使用FFmpeg提取视频元数据
        # import ffmpeg
        # probe = ffmpeg.probe(video_path)
        # video_info = next(s for s in probe['streams'] if s['codec_type'] == 'video')

        # Mock元数据
        metadata = {
            'duration': 120.5,
            'resolution': '1920x1080',
            'fps': 30,
            'codec': 'h264',
            'file_size': video.file_size
        }

        # 更新视频记录
        video.duration = metadata['duration']
        video.resolution = metadata['resolution']
        video.fps = metadata['fps']
        video.codec = metadata['codec']
        db.commit()

        logger.info(f"视频元数据提取完成: video_id={video_id}")

        return metadata

    finally:
        db.close()


@celery_app.task(queue='video_analysis', priority=7)
def generate_video_thumbnail(video_id: int) -> str:
    """
    生成视频缩略图

    Args:
        video_id: 视频ID

    Returns:
        缩略图路径
    """
    db = SessionLocal()

    try:
        video = db.query(Video).filter(Video.id == video_id).first()
        if not video:
            raise ValueError(f"视频不存在: video_id={video_id}")

        # TODO: 使用FFmpeg生成缩略图
        # ffmpeg -i input.mp4 -ss 00:00:05 -vframes 1 thumbnail.jpg

        # Mock缩略图路径
        thumbnail_path = f"thumbnails/{video_id}_thumb.jpg"

        # 更新视频记录
        video.thumbnail_path = thumbnail_path
        db.commit()

        logger.info(f"视频缩略图生成完成: video_id={video_id}")

        return thumbnail_path

    finally:
        db.close()
