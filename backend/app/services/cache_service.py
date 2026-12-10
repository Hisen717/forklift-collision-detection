"""Redis缓存服务"""
import redis.asyncio as redis
from typing import Optional, Any
import json
import logging
from datetime import timedelta
from ..core.config import settings

logger = logging.getLogger(__name__)


class CacheService:
    """Redis缓存服务"""

    def __init__(self):
        """初始化Redis连接"""
        self.redis: Optional[redis.Redis] = None

    async def connect(self):
        """建立Redis连接"""
        try:
            self.redis = await redis.from_url(
                settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True
            )
            await self.redis.ping()
            logger.info("Redis连接成功")
        except Exception as e:
            logger.error(f"Redis连接失败: {e}")
            raise

    async def disconnect(self):
        """关闭Redis连接"""
        if self.redis:
            await self.redis.close()
            logger.info("Redis连接已关闭")

    async def get(self, key: str) -> Optional[Any]:
        """
        获取缓存值

        Args:
            key: 缓存键

        Returns:
            缓存值，不存在返回None
        """
        try:
            value = await self.redis.get(key)
            if value:
                return json.loads(value)
            return None
        except Exception as e:
            logger.error(f"获取缓存失败 {key}: {e}")
            return None

    async def set(
        self,
        key: str,
        value: Any,
        expire: Optional[int] = None
    ) -> bool:
        """
        设置缓存值

        Args:
            key: 缓存键
            value: 缓存值
            expire: 过期时间（秒）

        Returns:
            是否成功
        """
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            if expire:
                await self.redis.setex(key, expire, serialized)
            else:
                await self.redis.set(key, serialized)
            return True
        except Exception as e:
            logger.error(f"设置缓存失败 {key}: {e}")
            return False

    async def delete(self, key: str) -> bool:
        """
        删除缓存

        Args:
            key: 缓存键

        Returns:
            是否成功
        """
        try:
            await self.redis.delete(key)
            return True
        except Exception as e:
            logger.error(f"删除缓存失败 {key}: {e}")
            return False

    async def exists(self, key: str) -> bool:
        """
        检查缓存是否存在

        Args:
            key: 缓存键

        Returns:
            是否存在
        """
        try:
            return await self.redis.exists(key) > 0
        except Exception as e:
            logger.error(f"检查缓存失败 {key}: {e}")
            return False

    async def expire(self, key: str, seconds: int) -> bool:
        """
        设置过期时间

        Args:
            key: 缓存键
            seconds: 过期时间（秒）

        Returns:
            是否成功
        """
        try:
            await self.redis.expire(key, seconds)
            return True
        except Exception as e:
            logger.error(f"设置过期时间失败 {key}: {e}")
            return False

    async def incr(self, key: str, amount: int = 1) -> Optional[int]:
        """
        递增计数器

        Args:
            key: 缓存键
            amount: 递增量

        Returns:
            递增后的值
        """
        try:
            return await self.redis.incrby(key, amount)
        except Exception as e:
            logger.error(f"递增计数器失败 {key}: {e}")
            return None

    async def decr(self, key: str, amount: int = 1) -> Optional[int]:
        """
        递减计数器

        Args:
            key: 缓存键
            amount: 递减量

        Returns:
            递减后的值
        """
        try:
            return await self.redis.decrby(key, amount)
        except Exception as e:
            logger.error(f"递减计数器失败 {key}: {e}")
            return None

    async def get_many(self, keys: list) -> dict:
        """
        批量获取缓存

        Args:
            keys: 缓存键列表

        Returns:
            键值对字典
        """
        try:
            values = await self.redis.mget(keys)
            result = {}
            for key, value in zip(keys, values):
                if value:
                    result[key] = json.loads(value)
            return result
        except Exception as e:
            logger.error(f"批量获取缓存失败: {e}")
            return {}

    async def set_many(self, mapping: dict, expire: Optional[int] = None) -> bool:
        """
        批量设置缓存

        Args:
            mapping: 键值对字典
            expire: 过期时间（秒）

        Returns:
            是否成功
        """
        try:
            pipe = self.redis.pipeline()
            for key, value in mapping.items():
                serialized = json.dumps(value, ensure_ascii=False)
                if expire:
                    pipe.setex(key, expire, serialized)
                else:
                    pipe.set(key, serialized)
            await pipe.execute()
            return True
        except Exception as e:
            logger.error(f"批量设置缓存失败: {e}")
            return False

    async def delete_pattern(self, pattern: str) -> int:
        """
        删除匹配模式的所有键

        Args:
            pattern: 键模式（支持通配符*）

        Returns:
            删除的键数量
        """
        try:
            keys = []
            async for key in self.redis.scan_iter(match=pattern):
                keys.append(key)
            if keys:
                return await self.redis.delete(*keys)
            return 0
        except Exception as e:
            logger.error(f"删除模式缓存失败 {pattern}: {e}")
            return 0

    async def get_ttl(self, key: str) -> int:
        """
        获取键的剩余生存时间

        Args:
            key: 缓存键

        Returns:
            剩余秒数，-1表示永久，-2表示不存在
        """
        try:
            return await self.redis.ttl(key)
        except Exception as e:
            logger.error(f"获取TTL失败 {key}: {e}")
            return -2

    # 业务缓存方法

    async def cache_video_info(self, video_id: int, video_data: dict, expire: int = 3600):
        """缓存视频信息"""
        key = f"video:{video_id}"
        await self.set(key, video_data, expire)

    async def get_video_info(self, video_id: int) -> Optional[dict]:
        """获取视频信息缓存"""
        key = f"video:{video_id}"
        return await self.get(key)

    async def cache_collision_stats(self, stats: dict, expire: int = 300):
        """缓存碰撞统计数据"""
        key = "collision:stats"
        await self.set(key, stats, expire)

    async def get_collision_stats(self) -> Optional[dict]:
        """获取碰撞统计缓存"""
        key = "collision:stats"
        return await self.get(key)

    async def cache_dashboard_data(self, data: dict, expire: int = 60):
        """缓存仪表盘数据"""
        key = "dashboard:data"
        await self.set(key, data, expire)

    async def get_dashboard_data(self) -> Optional[dict]:
        """获取仪表盘数据缓存"""
        key = "dashboard:data"
        return await self.get(key)

    async def rate_limit_check(self, key: str, limit: int, window: int) -> bool:
        """
        速率限制检查

        Args:
            key: 限制键（如用户ID或IP）
            limit: 限制次数
            window: 时间窗口（秒）

        Returns:
            是否允许请求
        """
        try:
            current = await self.incr(f"rate_limit:{key}")
            if current == 1:
                await self.expire(f"rate_limit:{key}", window)
            return current <= limit
        except Exception as e:
            logger.error(f"速率限制检查失败: {e}")
            return True  # 失败时允许请求


# 全局缓存服务实例
cache_service = CacheService()
