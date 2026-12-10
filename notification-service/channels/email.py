from typing import Optional, List
import aiosmtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.utils import formataddr
from ..core.config import settings


class EmailChannel:
    """邮件通知渠道"""

    def __init__(self):
        """初始化邮件渠道"""
        if not settings.SMTP_USER or not settings.SMTP_PASSWORD:
            raise ValueError("SMTP配置不完整")

    async def send(
        self,
        to_email: str,
        subject: str,
        html_content: str,
        text_content: Optional[str] = None,
        cc: Optional[List[str]] = None
    ) -> tuple[bool, Optional[str]]:
        """
        发送邮件

        Args:
            to_email: 收件人邮箱
            subject: 邮件主题
            html_content: HTML内容
            text_content: 纯文本内容（可选）
            cc: 抄送列表（可选）

        Returns:
            (是否成功, 错误信息)
        """
        try:
            # 创建邮件
            message = MIMEMultipart("alternative")
            message["From"] = formataddr((settings.SMTP_FROM_NAME, settings.SMTP_FROM_EMAIL))
            message["To"] = to_email
            message["Subject"] = subject

            if cc:
                message["Cc"] = ", ".join(cc)

            # 添加纯文本内容
            if text_content:
                part1 = MIMEText(text_content, "plain", "utf-8")
                message.attach(part1)

            # 添加HTML内容
            part2 = MIMEText(html_content, "html", "utf-8")
            message.attach(part2)

            # 发送邮件
            await aiosmtplib.send(
                message,
                hostname=settings.SMTP_HOST,
                port=settings.SMTP_PORT,
                username=settings.SMTP_USER,
                password=settings.SMTP_PASSWORD,
                use_tls=settings.SMTP_USE_TLS
            )

            return True, None

        except Exception as e:
            return False, str(e)

    def send_sync(
        self,
        to_email: str,
        subject: str,
        html_content: str,
        text_content: Optional[str] = None
    ) -> tuple[bool, Optional[str]]:
        """
        同步发送邮件（用于非异步环境）

        Args:
            to_email: 收件人邮箱
            subject: 邮件主题
            html_content: HTML内容
            text_content: 纯文本内容（可选）

        Returns:
            (是否成功, 错误信息)
        """
        import smtplib

        try:
            message = MIMEMultipart("alternative")
            message["From"] = formataddr((settings.SMTP_FROM_NAME, settings.SMTP_FROM_EMAIL))
            message["To"] = to_email
            message["Subject"] = subject

            if text_content:
                part1 = MIMEText(text_content, "plain", "utf-8")
                message.attach(part1)

            part2 = MIMEText(html_content, "html", "utf-8")
            message.attach(part2)

            with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT) as server:
                if settings.SMTP_USE_TLS:
                    server.starttls()
                server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
                server.send_message(message)

            return True, None

        except Exception as e:
            return False, str(e)
