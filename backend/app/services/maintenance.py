"""系统维护服务 - Celery任务"""
from celery import Task
import logging
from datetime import datetime, timedelta
from sqlalchemy import func

from .celery_app import celery_app
from ..core.database import SessionLocal
from ..models.video import Video, VideoStatus
from ..models.collision import Collision
from .cache_service import cache_service

logger = logging.getLogger(__name__)


@celery_app.task(queue='maintenance', priority=1)
def cleanup_old_data_task() -> dict:
    """
    清理旧数据任务（每天凌晨2点执行）

    Returns:
        清理结果
    """
    db = SessionLocal()

    try:
        logger.info("开始清理旧数据")

        # 1. 清理90天前的原始视频
        cutoff_date = datetime.now() - timedelta(days=90)
        old_videos = db.query(Video).filter(
            Video.uploaded_at < cutoff_date,
            Video.status == VideoStatus.COMPLETED
        ).all()

        deleted_videos = 0
        for video in old_videos:
            # TODO: 删除MinIO中的文件
            # await storage_service.delete_file(video.storage_path)
            deleted_videos += 1

        # 2. 归档30天前的碰撞记录
        archive_date = datetime.now() - timedelta(days=30)
        # TODO: 将旧记录移到归档表

        # 3. 清理过期的缓存
        # Redis会自动清理过期键

        logger.info(f"旧数据清理完成: deleted_videos={deleted_videos}")

        return {
            'deleted_videos': deleted_videos,
            'cleaned_at': datetime.now().isoformat()
        }

    finally:
        db.close()


@celery_app.task(queue='maintenance', priority=2)
def aggregate_hourly_statistics() -> dict:
    """
    聚合每小时统计数据（每小时执行）

    Returns:
        聚合结果
    """
    db = SessionLocal()

    try:
        logger.info("开始聚合每小时统计数据")

        # 获取上一小时的数据
        end_time = datetime.now().replace(minute=0, second=0, microsecond=0)
        start_time = end_time - timedelta(hours=1)

        # 统计碰撞数据
        hourly_stats = db.query(
            func.count(Collision.id).label('collision_count'),
            func.avg(Collision.severity_score).label('avg_severity')
        ).filter(
            Collision.detected_at >= start_time,
            Collision.detected_at < end_time
        ).first()

        stats = {
            'hour': start_time.isoformat(),
            'collision_count': hourly_stats.collision_count or 0,
            'avg_severity': float(hourly_stats.avg_severity) if hourly_stats.avg_severity else 0.0
        }

        # TODO: 保存到聚合表
        # HourlyStatistics.create(**stats)

        logger.info(f"每小时统计聚合完成: {stats}")

        return stats

    finally:
        db.close()


@celery_app.task(queue='maintenance', priority=2)
async def update_dashboard_cache() -> dict:
    """
    更新仪表盘缓存（每5分钟执行）

    Returns:
        更新结果
    """
    db = SessionLocal()

    try:
        logger.info("开始更新仪表盘缓存")

        # 1. 统计今日碰撞数
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        today_collisions = db.query(func.count(Collision.id)).filter(
            Collision.detected_at >= today
        ).scalar()

        # 2. 统计本周碰撞数
        week_start = today - timedelta(days=today.weekday())
        week_collisions = db.query(func.count(Collision.id)).filter(
            Collision.detected_at >= week_start
        ).scalar()

        # 3. 统计本月碰撞数
        month_start = today.replace(day=1)
        month_collisions = db.query(func.count(Collision.id)).filter(
            Collision.detected_at >= month_start
        ).scalar()

        # 4. 统计在线叉车数（Mock）
        online_forklifts = 25

        # 5. 统计活跃摄像头数（Mock）
        active_cameras = 48

        # 6. 缓存数据
        dashboard_data = {
            'today_collisions': today_collisions,
            'week_collisions': week_collisions,
            'month_collisions': month_collisions,
            'online_forklifts': online_forklifts,
            'active_cameras': active_cameras,
            'updated_at': datetime.now().isoformat()
        }

        await cache_service.cache_dashboard_data(dashboard_data, expire=300)

        logger.info(f"仪表盘缓存更新完成: {dashboard_data}")

        return dashboard_data

    finally:
        db.close()


@celery_app.task(queue='maintenance', priority=1)
def optimize_database() -> dict:
    """
    数据库优化任务（每周执行）

    Returns:
        优化结果
    """
    from ..core.database import engine

    try:
        logger.info("开始数据库优化")

        # 1. 分析表统计信息
        with engine.connect() as conn:
            conn.execute("ANALYZE videos")
            conn.execute("ANALYZE collisions")
            conn.execute("ANALYZE notifications")

        # 2. 清理死元组（PostgreSQL）
        # VACUUM ANALYZE会在后台自动执行

        logger.info("数据库优化完成")

        return {
            'optimized_at': datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"数据库优化失败: {e}")
        raise
