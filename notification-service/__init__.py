"""
通知服务模块

提供多渠道通知功能：
- 短信通知（阿里云/腾讯云）
- 邮件通知（SMTP）
- 企业微信通知
- 钉钉通知

包含通知规则引擎、去重、限流等功能
"""

from .service import notification_service
from .api import router
from .rules import NotificationEngine, create_default_rules
from .channels import SMSChannel, EmailChannel, WeChatChannel, DingTalkChannel

__version__ = "1.0.0"

__all__ = [
    "notification_service",
    "router",
    "NotificationEngine",
    "create_default_rules",
    "SMSChannel",
    "EmailChannel",
    "WeChatChannel",
    "DingTalkChannel"
]
