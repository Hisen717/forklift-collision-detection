from typing import Optional, Dict, Any
import requests
import time
import hmac
import hashlib
import base64
import urllib.parse
from ..core.config import settings


class DingTalkChannel:
    """钉钉通知渠道"""

    def __init__(self):
        """初始化钉钉渠道"""
        self.access_token: Optional[str] = None
        self.token_expires_at: int = 0

    def _get_access_token(self) -> Optional[str]:
        """获取钉钉access_token"""
        if self.access_token and time.time() < self.token_expires_at:
            return self.access_token

        if not settings.DINGTALK_APP_KEY or not settings.DINGTALK_APP_SECRET:
            return None

        try:
            url = "https://oapi.dingtalk.com/gettoken"
            params = {
                "appkey": settings.DINGTALK_APP_KEY,
                "appsecret": settings.DINGTALK_APP_SECRET
            }

            response = requests.get(url, params=params, timeout=10)
            result = response.json()

            if result.get("errcode") == 0:
                self.access_token = result["access_token"]
                self.token_expires_at = int(time.time()) + result["expires_in"] - 300
                return self.access_token
            else:
                print(f"获取钉钉token失败: {result}")
                return None

        except Exception as e:
            print(f"获取钉钉token异常: {e}")
            return None

    def _generate_sign(self, timestamp: int, secret: str) -> str:
        """生成webhook签名"""
        string_to_sign = f"{timestamp}\n{secret}"
        hmac_code = hmac.new(
            secret.encode("utf-8"),
            string_to_sign.encode("utf-8"),
            digestmod=hashlib.sha256
        ).digest()
        sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
        return sign

    def send_webhook(
        self,
        content: str,
        msg_type: str = "text",
        at_mobiles: Optional[list] = None,
        at_all: bool = False
    ) -> tuple[bool, Optional[str]]:
        """
        通过Webhook发送群机器人消息

        Args:
            content: 消息内容
            msg_type: 消息类型 (text/markdown)
            at_mobiles: @的手机号列表
            at_all: 是否@所有人

        Returns:
            (是否成功, 错误信息)
        """
        if not settings.DINGTALK_WEBHOOK_URL:
            return False, "未配置DINGTALK_WEBHOOK_URL"

        try:
            url = settings.DINGTALK_WEBHOOK_URL

            # 如果配置了签名密钥，添加签名
            if settings.DINGTALK_WEBHOOK_SECRET:
                timestamp = int(time.time() * 1000)
                sign = self._generate_sign(timestamp, settings.DINGTALK_WEBHOOK_SECRET)
                url = f"{url}&timestamp={timestamp}&sign={sign}"

            data = {"msgtype": msg_type}

            if msg_type == "text":
                data["text"] = {"content": content}
                data["at"] = {
                    "atMobiles": at_mobiles or [],
                    "isAtAll": at_all
                }
            elif msg_type == "markdown":
                data["markdown"] = {
                    "title": "叉车安全监控",
                    "text": content
                }
                data["at"] = {
                    "atMobiles": at_mobiles or [],
                    "isAtAll": at_all
                }

            response = requests.post(url, json=data, timeout=10)
            result = response.json()

            if result.get("errcode") == 0:
                return True, None
            else:
                return False, result.get("errmsg", "发送失败")

        except Exception as e:
            return False, str(e)

    def send_work_notification(
        self,
        user_ids: str,
        content: str
    ) -> tuple[bool, Optional[str]]:
        """
        发送工作通知（需要企业内部应用）

        Args:
            user_ids: 用户ID列表，多个用逗号分隔
            content: 消息内容

        Returns:
            (是否成功, 错误信息)
        """
        access_token = self._get_access_token()
        if not access_token:
            return False, "无法获取access_token"

        try:
            url = f"https://oapi.dingtalk.com/topapi/message/corpconversation/asyncsend_v2?access_token={access_token}"

            data = {
                "agent_id": settings.DINGTALK_APP_KEY,
                "userid_list": user_ids,
                "msg": {
                    "msgtype": "text",
                    "text": {"content": content}
                }
            }

            response = requests.post(url, json=data, timeout=10)
            result = response.json()

            if result.get("errcode") == 0:
                return True, None
            else:
                return False, result.get("errmsg", "发送失败")

        except Exception as e:
            return False, str(e)

    def send(
        self,
        content: str,
        user_ids: Optional[str] = None,
        use_webhook: bool = True,
        at_all: bool = False
    ) -> tuple[bool, Optional[str]]:
        """
        发送钉钉通知

        Args:
            content: 消息内容
            user_ids: 用户ID（工作通知模式）
            use_webhook: 是否使用webhook模式
            at_all: 是否@所有人（webhook模式）

        Returns:
            (是否成功, 错误信息)
        """
        if use_webhook:
            return self.send_webhook(content, at_all=at_all)
        else:
            if not user_ids:
                return False, "工作通知模式需要指定user_ids"
            return self.send_work_notification(user_ids, content)
