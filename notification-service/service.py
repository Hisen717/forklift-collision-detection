from typing import Dict, Any, Optional
from datetime import datetime
from ..channels import SMSChannel, EmailChannel, WeChatChannel, DingTalkChannel
from ..rules import NotificationEngine, create_default_rules
from ..templates import (
    format_sms_content,
    render_collision_alert_email,
    render_system_alert_email
)
from ..core import deduplicator, rate_limiter, settings


class NotificationService:
    """通知服务"""

    def __init__(self):
        # 初始化渠道
        self.sms_channel: Optional[SMSChannel] = None
        self.email_channel: Optional[EmailChannel] = None
        self.wechat_channel: Optional[WeChatChannel] = None
        self.dingtalk_channel: Optional[DingTalkChannel] = None

        # 初始化规则引擎
        self.engine = create_default_rules()

        # 初始化渠道
        self._init_channels()

    def _init_channels(self):
        """初始化通知渠道"""
        try:
            if settings.ALIYUN_ACCESS_KEY_ID or settings.TENCENT_SECRET_ID:
                provider = "aliyun" if settings.ALIYUN_ACCESS_KEY_ID else "tencent"
                self.sms_channel = SMSChannel(provider=provider)
        except Exception as e:
            print(f"短信渠道初始化失败: {e}")

        try:
            if settings.SMTP_USER:
                self.email_channel = EmailChannel()
        except Exception as e:
            print(f"邮件渠道初始化失败: {e}")

        try:
            if settings.WECHAT_CORP_ID or settings.WECHAT_WEBHOOK_URL:
                self.wechat_channel = WeChatChannel()
        except Exception as e:
            print(f"企业微信渠道初始化失败: {e}")

        try:
            if settings.DINGTALK_APP_KEY or settings.DINGTALK_WEBHOOK_URL:
                self.dingtalk_channel = DingTalkChannel()
        except Exception as e:
            print(f"钉钉渠道初始化失败: {e}")

    def send_notification(
        self,
        user_id: int,
        channel: str,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]] = None
    ) -> tuple[bool, Optional[str]]:
        """
        发送通知

        Args:
            user_id: 用户ID
            channel: 通知渠道
            title: 通知标题
            message: 通知内容
            data: 额外数据

        Returns:
            (是否成功, 错误信息)
        """
        # 去重检查
        if deduplicator.is_duplicate(user_id, channel, title, message):
            return False, "重复通知，已跳过"

        # 限流检查
        allowed, error_msg = rate_limiter.check_rate_limit(user_id, channel)
        if not allowed:
            return False, error_msg

        # 根据渠道发送
        if channel == "sms":
            return self._send_sms(user_id, title, message, data)
        elif channel == "email":
            return self._send_email(user_id, title, message, data)
        elif channel == "wechat":
            return self._send_wechat(user_id, title, message, data)
        elif channel == "dingtalk":
            return self._send_dingtalk(user_id, title, message, data)
        else:
            return False, f"不支持的渠道: {channel}"

    def _send_sms(
        self,
        user_id: int,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]]
    ) -> tuple[bool, Optional[str]]:
        """发送短信"""
        if not self.sms_channel:
            return False, "短信渠道未配置"

        try:
            # 获取用户手机号（这里需要从数据库查询）
            phone_number = data.get("phone_number") if data else None
            if not phone_number:
                return False, "未找到用户手机号"

            # 格式化短信内容
            template_name = data.get("template_name", "collision_alert") if data else "collision_alert"
            template_params = data.get("template_params", {}) if data else {}

            provider = "aliyun" if settings.ALIYUN_ACCESS_KEY_ID else "tencent"
            template_info = format_sms_content(template_name, template_params, provider)

            return self.sms_channel.send(
                phone_number,
                template_info["template_code"],
                template_info["params"]
            )

        except Exception as e:
            return False, str(e)

    def _send_email(
        self,
        user_id: int,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]]
    ) -> tuple[bool, Optional[str]]:
        """发送邮件"""
        if not self.email_channel:
            return False, "邮件渠道未配置"

        try:
            # 获取用户邮箱（这里需要从数据库查询）
            email = data.get("email") if data else None
            if not email:
                return False, "未找到用户邮箱"

            # 渲染邮件内容
            email_type = data.get("email_type", "collision_alert") if data else "collision_alert"
            email_data = data.get("email_data", {}) if data else {}

            if email_type == "collision_alert":
                subject, html_content = render_collision_alert_email(email_data)
            elif email_type == "system_alert":
                subject, html_content = render_system_alert_email(email_data)
            else:
                subject = title
                html_content = f"<html><body><p>{message}</p></body></html>"

            return self.email_channel.send_sync(email, subject, html_content)

        except Exception as e:
            return False, str(e)

    def _send_wechat(
        self,
        user_id: int,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]]
    ) -> tuple[bool, Optional[str]]:
        """发送企业微信"""
        if not self.wechat_channel:
            return False, "企业微信渠道未配置"

        try:
            content = f"{title}\n\n{message}"
            use_webhook = data.get("use_webhook", True) if data else True
            user_ids = data.get("user_ids") if data else None

            return self.wechat_channel.send(content, user_ids, use_webhook)

        except Exception as e:
            return False, str(e)

    def _send_dingtalk(
        self,
        user_id: int,
        title: str,
        message: str,
        data: Optional[Dict[str, Any]]
    ) -> tuple[bool, Optional[str]]:
        """发送钉钉"""
        if not self.dingtalk_channel:
            return False, "钉钉渠道未配置"

        try:
            content = f"{title}\n\n{message}"
            use_webhook = data.get("use_webhook", True) if data else True
            user_ids = data.get("user_ids") if data else None
            at_all = data.get("at_all", False) if data else False

            return self.dingtalk_channel.send(content, user_ids, use_webhook, at_all)

        except Exception as e:
            return False, str(e)

    def process_collision_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理碰撞事件，根据规则发送通知

        Args:
            event: 碰撞事件数据

        Returns:
            处理结果
        """
        # 评估规则
        result = self.engine.evaluate(event)

        if not result["should_notify"]:
            return {
                "success": True,
                "message": "无需通知",
                "matched_rules": result["matched_rules"]
            }

        # 发送通知
        notifications_sent = []
        notifications_failed = []

        for channel in result["channels"]:
            recipients = result["recipients"].get(channel, [])

            for recipient in recipients:
                success, error = self.send_notification(
                    user_id=event.get("user_id", 0),
                    channel=channel,
                    title=event.get("title", "碰撞报警"),
                    message=event.get("message", ""),
                    data={
                        **event,
                        "phone_number": recipient if channel == "sms" else None,
                        "email": recipient if channel == "email" else None,
                        "user_ids": recipient if channel in ["wechat", "dingtalk"] else None
                    }
                )

                if success:
                    notifications_sent.append({
                        "channel": channel,
                        "recipient": recipient
                    })
                else:
                    notifications_failed.append({
                        "channel": channel,
                        "recipient": recipient,
                        "error": error
                    })

        return {
            "success": len(notifications_sent) > 0,
            "matched_rules": result["matched_rules"],
            "notifications_sent": notifications_sent,
            "notifications_failed": notifications_failed
        }


# 全局服务实例
notification_service = NotificationService()
