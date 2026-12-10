import redis
import time
from typing import Optional
from .config import settings


class RateLimiter:
    """通知限流器"""

    def __init__(self):
        self.redis_client: Optional[redis.Redis] = None
        if settings.RATE_LIMIT_ENABLED:
            try:
                self.redis_client = redis.Redis(
                    host=settings.REDIS_HOST,
                    port=settings.REDIS_PORT,
                    db=settings.REDIS_DB,
                    password=settings.REDIS_PASSWORD,
                    decode_responses=True
                )
            except Exception as e:
                print(f"Redis连接失败，限流功能将被禁用: {e}")

    def check_rate_limit(self, user_id: int, channel: str) -> tuple[bool, Optional[str]]:
        """
        检查是否超过限流阈值

        Returns:
            (是否允许发送, 错误信息)
        """
        if not settings.RATE_LIMIT_ENABLED or not self.redis_client:
            return True, None

        try:
            current_time = int(time.time())
            minute_key = f"rate_limit:{user_id}:{channel}:minute:{current_time // 60}"
            hour_key = f"rate_limit:{user_id}:{channel}:hour:{current_time // 3600}"

            # 检查每分钟限制
            minute_count = self.redis_client.get(minute_key)
            if minute_count and int(minute_count) >= settings.RATE_LIMIT_MAX_PER_MINUTE:
                return False, f"超过每分钟发送限制({settings.RATE_LIMIT_MAX_PER_MINUTE}次)"

            # 检查每小时限制
            hour_count = self.redis_client.get(hour_key)
            if hour_count and int(hour_count) >= settings.RATE_LIMIT_MAX_PER_HOUR:
                return False, f"超过每小时发送限制({settings.RATE_LIMIT_MAX_PER_HOUR}次)"

            # 增加计数
            pipe = self.redis_client.pipeline()
            pipe.incr(minute_key)
            pipe.expire(minute_key, 120)  # 2分钟过期
            pipe.incr(hour_key)
            pipe.expire(hour_key, 7200)  # 2小时过期
            pipe.execute()

            return True, None

        except Exception as e:
            print(f"限流检查失败: {e}")
            return True, None  # 失败时允许发送


rate_limiter = RateLimiter()
