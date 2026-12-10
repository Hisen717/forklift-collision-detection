from typing import Optional, Dict, Any
import requests
import time
import json
from ..core.config import settings


class WeChatChannel:
    """企业微信通知渠道"""

    def __init__(self):
        """初始化企业微信渠道"""
        self.access_token: Optional[str] = None
        self.token_expires_at: int = 0

    def _get_access_token(self) -> Optional[str]:
        """获取企业微信access_token"""
        # 检查token是否过期
        if self.access_token and time.time() < self.token_expires_at:
            return self.access_token

        if not settings.WECHAT_CORP_ID or not settings.WECHAT_CORP_SECRET:
            return None

        try:
            url = "https://qyapi.weixin.qq.com/cgi-bin/gettoken"
            params = {
                "corpid": settings.WECHAT_CORP_ID,
                "corpsecret": settings.WECHAT_CORP_SECRET
            }

            response = requests.get(url, params=params, timeout=10)
            result = response.json()

            if result.get("errcode") == 0:
                self.access_token = result["access_token"]
                # 提前5分钟过期
                self.token_expires_at = int(time.time()) + result["expires_in"] - 300
                return self.access_token
            else:
                print(f"获取企业微信token失败: {result}")
                return None

        except Exception as e:
            print(f"获取企业微信token异常: {e}")
            return None

    def send_message(
        self,
        user_ids: str,
        content: str,
        msg_type: str = "text"
    ) -> tuple[bool, Optional[str]]:
        """
        发送企业微信消息（应用消息）

        Args:
            user_ids: 用户ID列表，多个用|分隔，@all表示全部
            content: 消息内容
            msg_type: 消息类型 (text/markdown)

        Returns:
            (是否成功, 错误信息)
        """
        access_token = self._get_access_token()
        if not access_token:
            return False, "无法获取access_token"

        if not settings.WECHAT_AGENT_ID:
            return False, "未配置WECHAT_AGENT_ID"

        try:
            url = f"https://qyapi.weixin.qq.com/cgi-bin/message/send?access_token={access_token}"

            data = {
                "touser": user_ids,
                "msgtype": msg_type,
                "agentid": settings.WECHAT_AGENT_ID,
            }

            if msg_type == "text":
                data["text"] = {"content": content}
            elif msg_type == "markdown":
                data["markdown"] = {"content": content}

            response = requests.post(url, json=data, timeout=10)
            result = response.json()

            if result.get("errcode") == 0:
                return True, None
            else:
                return False, result.get("errmsg", "发送失败")

        except Exception as e:
            return False, str(e)

    def send_webhook(
        self,
        content: str,
        msg_type: str = "text",
        mentioned_list: Optional[list] = None
    ) -> tuple[bool, Optional[str]]:
        """
        通过Webhook发送群机器人消息

        Args:
            content: 消息内容
            msg_type: 消息类型 (text/markdown)
            mentioned_list: @的用户列表

        Returns:
            (是否成��, 错误信息)
        """
        if not settings.WECHAT_WEBHOOK_URL:
            return False, "未配置WECHAT_WEBHOOK_URL"

        try:
            data = {"msgtype": msg_type}

            if msg_type == "text":
                data["text"] = {
                    "content": content,
                    "mentioned_list": mentioned_list or []
                }
            elif msg_type == "markdown":
                data["markdown"] = {"content": content}

            response = requests.post(
                settings.WECHAT_WEBHOOK_URL,
                json=data,
                timeout=10
            )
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
        use_webhook: bool = False
    ) -> tuple[bool, Optional[str]]:
        """
        发送企业微信通知

        Args:
            content: 消息内容
            user_ids: 用户ID（应用消息模式）
            use_webhook: 是否使用webhook模式

        Returns:
            (是否成功, 错误信息)
        """
        if use_webhook:
            return self.send_webhook(content)
        else:
            if not user_ids:
                return False, "应用消息模式需要指定user_ids"
            return self.send_message(user_ids, content)
