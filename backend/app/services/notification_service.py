"""通知服务 - Celery任务"""
from celery import Task
import logging
from datetime import datetime
from typing import List, Dict

from .celery_app import celery_app
from ..core.database import SessionLocal
from ..models.collision import Collision
from ..models.notification import Notification, NotificationChannel, NotificationStatus

logger = logging.getLogger(__name__)


class NotificationTask(Task):
    """通知任务基类"""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """任务失败处理"""
        collision_id = args[0] if args else None
        logger.error(f"通知发送失败: collision_id={collision_id}, error={exc}")


@celery_app.task(
    bind=True,
    base=NotificationTask,
    max_retries=3,
    default_retry_delay=30,
    queue='notifications',
    priority=7
)
def send_notification_task(self, collision_id: int) -> dict:
    """
    发送碰撞通知任务

    Args:
        collision_id: 碰撞事件ID

    Returns:
        发送结果
    """
    db = SessionLocal()

    try:
        # 1. 获取碰撞信息
        collision = db.query(Collision).filter(Collision.id == collision_id).first()
        if not collision:
            raise ValueError(f"碰撞事件不存在: collision_id={collision_id}")

        logger.info(f"开始发送碰撞通知: collision_id={collision_id}, severity={collision.severity_score}")

        # 2. 根据严重程度选择通知渠道
        channels = select_notification_channels(collision.severity_score)

        # 3. 获取通知接收者
        recipients = get_notification_recipients(collision)

        # 4. 发送通知到各个渠道
        results = {}
        for channel in channels:
            try:
                if channel == 'websocket':
                    # WebSocket实时推送
                    result = send_websocket_notification(collision)
                elif channel == 'wechat':
                    # 企业微信通知
                    result = send_wechat_notification(collision, recipients)
                elif channel == 'sms':
                    # 短信通知
                    result = send_sms_notification(collision, recipients)
                elif channel == 'email':
                    # 邮件通知
                    result = send_email_notification(collision, recipients)

                results[channel] = {'status': 'success', 'result': result}

                # 记录通知记录
                create_notification_record(db, collision_id, channel, recipients, 'sent')

            except Exception as e:
                logger.error(f"通知发送失败: channel={channel}, error={e}")
                results[channel] = {'status': 'failed', 'error': str(e)}
                create_notification_record(db, collision_id, channel, recipients, 'failed', str(e))

        logger.info(f"碰撞通知发送完成: collision_id={collision_id}, results={results}")

        return {
            'collision_id': collision_id,
            'channels': channels,
            'results': results,
            'sent_at': datetime.now().isoformat()
        }

    except Exception as exc:
        logger.error(f"通知任务异常: collision_id={collision_id}, error={exc}")

        # 重试
        if self.request.retries < self.max_retries:
            retry_delay = 30 * (2 ** self.request.retries)
            raise self.retry(exc=exc, countdown=retry_delay)
        else:
            raise

    finally:
        db.close()


def select_notification_channels(severity_score: float) -> List[str]:
    """
    根据严重程度选择通知渠道

    Args:
        severity_score: 严重程度分数 (0-1)

    Returns:
        通知渠道列表
    """
    channels = ['websocket']  # WebSocket始终推送

    if severity_score >= 0.8:
        # 高危：所有渠道
        channels.extend(['sms', 'wechat', 'email'])
    elif severity_score >= 0.5:
        # 中危：企业微信 + 邮件
        channels.extend(['wechat', 'email'])
    else:
        # 低危：仅WebSocket
        pass

    return channels


def get_notification_recipients(collision: Collision) -> List[Dict]:
    """
    获取通知接收者

    Args:
        collision: 碰撞事件

    Returns:
        接收者列表
    """
    # TODO: 根据碰撞事件获取相关人员
    # - 司机
    # - 主管
    # - 安全负责人

    # Mock接收者
    recipients = [
        {'type': 'role', 'name': 'supervisor', 'phone': '13800138000', 'email': 'supervisor@example.com'},
        {'type': 'role', 'name': 'safety_officer', 'phone': '13800138001', 'email': 'safety@example.com'}
    ]

    return recipients


def send_websocket_notification(collision: Collision) -> dict:
    """
    发送WebSocket通知

    Args:
        collision: 碰撞事件

    Returns:
        发送结果
    """
    from .websocket_service import websocket_manager
    import asyncio

    # 构造通知消息
    message = {
        'collision_id': collision.id,
        'severity': get_severity_level(collision.severity_score),
        'location': collision.location or '未知位置',
        'time': collision.detected_at.isoformat() if collision.detected_at else None,
        'description': collision.description
    }

    # 异步推送
    asyncio.create_task(websocket_manager.notify_collision(message))

    return {'status': 'sent', 'message': 'WebSocket推送成功'}


def send_wechat_notification(collision: Collision, recipients: List[Dict]) -> dict:
    """
    发送企业微信通知

    Args:
        collision: 碰撞事件
        recipients: 接收者列表

    Returns:
        发送结果
    """
    # TODO: 实际的企业微信API调用
    # import requests
    # webhook_url = settings.WECHAT_WEBHOOK
    # response = requests.post(webhook_url, json=message)

    logger.info(f"企业微信通知（Mock）: collision_id={collision.id}")

    return {'status': 'sent', 'recipients': len(recipients)}


def send_sms_notification(collision: Collision, recipients: List[Dict]) -> dict:
    """
    发送短信通知

    Args:
        collision: 碰撞事件
        recipients: 接收者列表

    Returns:
        发送结果
    """
    # TODO: 实际的短信API调用
    # from aliyunsdkcore.client import AcsClient
    # from aliyunsdkcore.request import CommonRequest

    logger.info(f"短信通知（Mock）: collision_id={collision.id}")

    return {'status': 'sent', 'recipients': len(recipients)}


def send_email_notification(collision: Collision, recipients: List[Dict]) -> dict:
    """
    发送邮件通知

    Args:
        collision: 碰撞事件
        recipients: 接收者列表

    Returns:
        发送结果
    """
    # TODO: 实际的邮件发送
    # import smtplib
    # from email.mime.text import MIMEText

    logger.info(f"邮件通知（Mock）: collision_id={collision.id}")

    return {'status': 'sent', 'recipients': len(recipients)}


def create_notification_record(
    db,
    collision_id: int,
    channel: str,
    recipients: List[Dict],
    status: str,
    error_message: str = None
):
    """
    创建通知记录

    Args:
        db: 数据库会话
        collision_id: 碰撞事件ID
        channel: 通知渠道
        recipients: 接收者列表
        status: 状态
        error_message: 错误消息
    """
    notification = Notification(
        collision_id=collision_id,
        channel=channel,
        recipient=json.dumps(recipients) if recipients else None,
        status=status,
        sent_at=datetime.now() if status == 'sent' else None,
        error_message=error_message
    )

    db.add(notification)
    db.commit()


def get_severity_level(severity_score: float) -> str:
    """
    获取严重程度等级

    Args:
        severity_score: 严重程度分数

    Returns:
        等级字符串
    """
    if severity_score >= 0.8:
        return 'high'
    elif severity_score >= 0.5:
        return 'medium'
    else:
        return 'low'


import json
