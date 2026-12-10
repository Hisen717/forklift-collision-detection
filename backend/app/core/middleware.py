"""API限流中间件"""
from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from ..services.cache_service import cache_service
import logging

logger = logging.getLogger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """API限流中间件"""

    def __init__(self, app, calls: int = 100, period: int = 60):
        """
        初始化限流中间件

        Args:
            app: FastAPI应用
            calls: 允许的请求次数
            period: 时间窗口（秒）
        """
        super().__init__(app)
        self.calls = calls
        self.period = period

    async def dispatch(self, request: Request, call_next):
        """处理请求"""
        # 跳过健康检查和文档路由
        if request.url.path in ["/health", "/docs", "/redoc", "/openapi.json"]:
            return await call_next(request)

        # 获取客户端标识（IP或用户ID）
        client_id = self._get_client_id(request)

        # 检查速率限制
        allowed = await cache_service.rate_limit_check(
            client_id,
            self.calls,
            self.period
        )

        if not allowed:
            logger.warning(f"速率限制触发: {client_id}")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="请求过于频繁，请稍后再试"
            )

        # 继续处理请求
        response = await call_next(request)
        return response

    def _get_client_id(self, request: Request) -> str:
        """获取客户端标识"""
        # 优先使用用户ID（如果已认证）
        if hasattr(request.state, "user") and request.state.user:
            return f"user:{request.state.user.id}"

        # 否则使用IP地址
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()
        else:
            client_ip = request.client.host

        return f"ip:{client_ip}"


class UploadRateLimitMiddleware(BaseHTTPMiddleware):
    """上传接口专用限流中间件"""

    def __init__(self, app, calls: int = 10, period: int = 3600):
        """
        初始化上传限流中间件

        Args:
            app: FastAPI应用
            calls: 允许的上传次数
            period: 时间窗口（秒，默认1小时）
        """
        super().__init__(app)
        self.calls = calls
        self.period = period

    async def dispatch(self, request: Request, call_next):
        """处理请求"""
        # 只对上传接口限流
        if not request.url.path.startswith("/api/v1/videos/upload"):
            return await call_next(request)

        # 获取用户ID
        if not hasattr(request.state, "user") or not request.state.user:
            return await call_next(request)

        user_id = request.state.user.id
        client_id = f"upload:user:{user_id}"

        # 检查速率限制
        allowed = await cache_service.rate_limit_check(
            client_id,
            self.calls,
            self.period
        )

        if not allowed:
            logger.warning(f"上传速率限制触发: user_id={user_id}")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"上传次数超过限制（{self.calls}次/{self.period}秒），请稍后再试"
            )

        # 继续处理请求
        response = await call_next(request)
        return response
