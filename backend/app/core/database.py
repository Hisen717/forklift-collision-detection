from sqlalchemy import create_engine, event, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool
from .config import settings
import logging

logger = logging.getLogger(__name__)

# 创建数据库引擎（优化连接池配置）
engine = create_engine(
    settings.DATABASE_URL,
    poolclass=QueuePool,
    pool_size=20,  # 连接池大小
    max_overflow=40,  # 最大溢出连接数
    pool_pre_ping=True,  # 连接前检查
    pool_recycle=3600,  # 连接回收时间（秒）
    pool_timeout=30,  # 获取连接超时时间
    echo=settings.DEBUG,  # 调试模式下打印SQL
    connect_args={
        "connect_timeout": 10,
        "options": "-c timezone=utc"
    }
)

# 创建会话工厂
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False  # 提交后不过期对象
)

# 创建基类
Base = declarative_base()


# 数据库连接事件监听
@event.listens_for(engine, "connect")
def receive_connect(dbapi_conn, connection_record):
    """连接建立时的回调"""
    logger.debug("数据库连接已建立")


@event.listens_for(engine, "checkout")
def receive_checkout(dbapi_conn, connection_record, connection_proxy):
    """从连接池获取连接时的回调"""
    logger.debug("从连接池获取连接")


def get_db():
    """获取数据库会话"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


async def init_timescaledb():
    """初始化TimescaleDB扩展和超表"""
    try:
        with engine.connect() as conn:
            # 启用TimescaleDB扩展
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;"))
            conn.commit()

            # 创建碰撞事件超表（如果表已存在）
            try:
                conn.execute(text("""
                    SELECT create_hypertable(
                        'collisions',
                        'detected_at',
                        if_not_exists => TRUE,
                        chunk_time_interval => INTERVAL '1 day'
                    );
                """))
                conn.commit()
                logger.info("TimescaleDB超表创建成功")
            except Exception as e:
                logger.warning(f"创建超表失败（可能已存在）: {e}")

            # 创建连续聚合视图（每小时碰撞统计）
            try:
                conn.execute(text("""
                    CREATE MATERIALIZED VIEW IF NOT EXISTS collision_hourly_stats
                    WITH (timescaledb.continuous) AS
                    SELECT
                        time_bucket('1 hour', detected_at) AS hour,
                        camera_id,
                        COUNT(*) as collision_count,
                        AVG(severity_score) as avg_severity
                    FROM collisions
                    GROUP BY hour, camera_id
                    WITH NO DATA;
                """))
                conn.commit()

                # 添加刷新策略
                conn.execute(text("""
                    SELECT add_continuous_aggregate_policy('collision_hourly_stats',
                        start_offset => INTERVAL '3 hours',
                        end_offset => INTERVAL '1 hour',
                        schedule_interval => INTERVAL '1 hour',
                        if_not_exists => TRUE
                    );
                """))
                conn.commit()
                logger.info("TimescaleDB连续聚合视图创建成功")
            except Exception as e:
                logger.warning(f"创建连续聚合视图失败: {e}")

    except Exception as e:
        logger.error(f"初始化TimescaleDB失败: {e}")
        raise


async def create_indexes():
    """创建性能优化索引"""
    try:
        with engine.connect() as conn:
            # 视频表索引
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
                CREATE INDEX IF NOT EXISTS idx_videos_camera_id ON videos(camera_id);
                CREATE INDEX IF NOT EXISTS idx_videos_uploaded_at ON videos(uploaded_at DESC);
            """))

            # 碰撞表索引
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_collisions_video_id ON collisions(video_id);
                CREATE INDEX IF NOT EXISTS idx_collisions_camera_id ON collisions(camera_id);
                CREATE INDEX IF NOT EXISTS idx_collisions_severity ON collisions(severity_score DESC);
                CREATE INDEX IF NOT EXISTS idx_collisions_detected_at ON collisions(detected_at DESC);
            """))

            # 用户表索引
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
                CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);
            """))

            conn.commit()
            logger.info("数据库索引创建成功")
    except Exception as e:
        logger.error(f"创建索引失败: {e}")


def get_db_stats():
    """获取数据库连接池统计信息"""
    return {
        "pool_size": engine.pool.size(),
        "checked_in": engine.pool.checkedin(),
        "checked_out": engine.pool.checkedout(),
        "overflow": engine.pool.overflow(),
        "total_connections": engine.pool.size() + engine.pool.overflow()
    }
