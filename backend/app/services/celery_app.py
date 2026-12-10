"""Celery应用配置"""
from celery import Celery
from celery.schedules import crontab
from ..core.config import settings
import logging

logger = logging.getLogger(__name__)

# 创建Celery应用
celery_app = Celery(
    'forklift_detection',
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND
)

# Celery配置
celery_app.conf.update(
    # 序列化配置
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',

    # 时区配置
    timezone='Asia/Shanghai',
    enable_utc=True,

    # 任务路由配置（5个优先级队列）
    task_routes={
        # 实时帧分析队列（最高优先级）
        'app.services.collision_detector.analyze_frame_task': {
            'queue': 'realtime_analysis',
            'routing_key': 'realtime.analysis',
            'priority': 10
        },

        # 视频分析队列（高优先级）
        'app.services.video_processor.analyze_video_task': {
            'queue': 'video_analysis',
            'routing_key': 'video.analysis',
            'priority': 9
        },

        # 通知队列（中优先级）
        'app.services.notification_service.send_notification_task': {
            'queue': 'notifications',
            'routing_key': 'notification.send',
            'priority': 7
        },

        # 报表生成队列（低优先级）
        'app.services.report_service.generate_report_task': {
            'queue': 'reports',
            'routing_key': 'report.generate',
            'priority': 3
        },

        # 数据清理队列（最低优先级）
        'app.services.maintenance.cleanup_old_data_task': {
            'queue': 'maintenance',
            'routing_key': 'maintenance.cleanup',
            'priority': 1
        }
    },

    # 任务执行配置
    task_acks_late=True,  # 任务执行完成后才确认
    task_reject_on_worker_lost=True,  # Worker丢失时拒绝任务
    task_track_started=True,  # 跟踪任务开始状态

    # 性能优化
    worker_prefetch_multiplier=1,  # 防止任务积压，每次只预取1个任务
    worker_max_tasks_per_child=50,  # 防止内存泄漏，每个worker最多执行50个任务后重启
    worker_disable_rate_limits=False,  # 启用速率限制

    # 结果过期时间
    result_expires=3600,  # 结果保留1小时

    # 任务超时配置
    task_soft_time_limit=300,  # 软超时5分钟
    task_time_limit=600,  # 硬超时10分钟

    # 定时任务配置
    beat_schedule={
        # 每小时聚合统计数据
        'aggregate-hourly-statistics': {
            'task': 'app.services.maintenance.aggregate_hourly_statistics',
            'schedule': crontab(minute=0),  # 每小时执行
            'options': {'queue': 'maintenance'}
        },

        # 每天清理旧数据
        'cleanup-old-data': {
            'task': 'app.services.maintenance.cleanup_old_data_task',
            'schedule': crontab(hour=2, minute=0),  # 每天凌晨2点执行
            'options': {'queue': 'maintenance'}
        },

        # 每5分钟更新仪表盘缓存
        'update-dashboard-cache': {
            'task': 'app.services.maintenance.update_dashboard_cache',
            'schedule': 300.0,  # 每5分钟
            'options': {'queue': 'maintenance'}
        }
    }
)

# 任务基类配置
celery_app.Task.track_started = True


# 任务事件监听
@celery_app.task(bind=True)
def debug_task(self):
    """调试任务"""
    logger.info(f'Request: {self.request!r}')


# Celery信号处理
from celery.signals import task_prerun, task_postrun, task_failure

@task_prerun.connect
def task_prerun_handler(sender=None, task_id=None, task=None, args=None, kwargs=None, **extra):
    """任务开始前的处理"""
    logger.info(f'任务开始: {task.name} [{task_id}]')


@task_postrun.connect
def task_postrun_handler(sender=None, task_id=None, task=None, args=None, kwargs=None, retval=None, **extra):
    """任务完成后的处理"""
    logger.info(f'任务完成: {task.name} [{task_id}]')


@task_failure.connect
def task_failure_handler(sender=None, task_id=None, exception=None, args=None, kwargs=None, traceback=None, einfo=None, **extra):
    """任务失败的处理"""
    logger.error(f'任务失败: {sender.name} [{task_id}] - {exception}')

    # TODO: 发送告警通知
    # send_alert_notification(
    #     title='Celery任务失败',
    #     message=f'任务 {sender.name} 执行失败: {exception}'
    # )


# 导出
__all__ = ['celery_app']
