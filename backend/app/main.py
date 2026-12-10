from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from .core.config import settings
from .core.middleware import RateLimitMiddleware, UploadRateLimitMiddleware
from .core.database import init_timescaledb, create_indexes, get_db_stats
from .services.cache_service import cache_service
from .api.v1 import auth, videos, collisions, users, notifications, dashboard, websocket
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时执行
    logger.info(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} 正在启动...")

    try:
        # 初始化Redis连接
        await cache_service.connect()
        logger.info("✅ Redis连接成功")

        # 初始化TimescaleDB
        await init_timescaledb()
        logger.info("✅ TimescaleDB初始化成功")

        # 创建数据库索引
        await create_indexes()
        logger.info("✅ 数据库索引创建成功")

        logger.info(f"📚 API文档: http://localhost:8000/docs")
        logger.info(f"🔌 WebSocket: ws://localhost:8000/api/v1/ws")

    except Exception as e:
        logger.error(f"❌ 启动失败: {e}")
        raise

    yield

    # 关闭时执行
    logger.info("👋 应用正在关闭...")
    await cache_service.disconnect()
    logger.info("✅ Redis连接已关闭")


# 创建FastAPI应用
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="基于AI的叉车碰撞检测与分析系统",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API限流中间件
app.add_middleware(RateLimitMiddleware, calls=100, period=60)
app.add_middleware(UploadRateLimitMiddleware, calls=10, period=3600)

# 注册路由
app.include_router(auth.router, prefix="/api/v1/auth", tags=["认证"])
app.include_router(users.router, prefix="/api/v1/users", tags=["用户管理"])
app.include_router(videos.router, prefix="/api/v1/videos", tags=["视频管理"])
app.include_router(collisions.router, prefix="/api/v1/collisions", tags=["碰撞事件"])
app.include_router(notifications.router, prefix="/api/v1/notifications", tags=["通知服务"])
app.include_router(dashboard.router, prefix="/api/v1/dashboard", tags=["仪表盘"])
app.include_router(websocket.router, prefix="/api/v1", tags=["WebSocket"])


@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "叉车碰撞检测系统 API",
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "websocket": "/api/v1/ws"
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    try:
        # 检查Redis连接
        redis_ok = await cache_service.redis.ping() if cache_service.redis else False

        # 检查数据库连接池
        db_stats = get_db_stats()

        return {
            "status": "healthy",
            "redis": "connected" if redis_ok else "disconnected",
            "database": {
                "status": "connected",
                "pool_stats": db_stats
            }
        }
    except Exception as e:
        logger.error(f"健康检查失败: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }
