import redis
import hashlib
import json
from typing import Optional
from .config import settings


class Deduplicator:
    """通知去重器"""

    def __init__(self):
        self.redis_client: Optional[redis.Redis] = None
        if settings.DEDUP_ENABLED:
            try:
                self.redis_client = redis.Redis(
                    host=settings.REDIS_HOST,
                    port=settings.REDIS_PORT,
                    db=settings.REDIS_DB,
                    password=settings.REDIS_PASSWORD,
                    decode_responses=True
                )
            except Exception as e:
                print(f"Redis连接失败，去重功能将被禁用: {e}")

    def _generate_key(self, user_id: int, channel: str, title: str, message: str) -> str:
        """生成去重键"""
        content = f"{user_id}:{channel}:{title}:{message}"
        hash_value = hashlib.md5(content.encode()).hexdigest()
        return f"dedup:{hash_value}"

    def is_duplicate(self, user_id: int, channel: str, title: str, message: str) -> bool:
        """
        检查是否为重复通知

        Returns:
            True: 重复通知，应该跳过
            False: 非重复通知，可以发送
        """
        if not settings.DEDUP_ENABLED or not self.redis_client:
            return False

        try:
            key = self._generate_key(user_id, channel, title, message)
            exists = self.redis_client.exists(key)

            if not exists:
                # 记录此通知，设置过期时间
                self.redis_client.setex(
                    key,
                    settings.DEDUP_WINDOW_SECONDS,
                    "1"
                )
                return False

            return True

        except Exception as e:
            print(f"去重检查失败: {e}")
            return False  # 失败时允许发送


deduplicator = Deduplicator()
