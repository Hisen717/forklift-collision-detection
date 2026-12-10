from pydantic_settings import BaseSettings
from typing import Optional


class NotificationSettings(BaseSettings):
    """通知服务配置"""

    # Redis配置
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: Optional[str] = None

    # 短信配置 - 阿里云
    ALIYUN_ACCESS_KEY_ID: Optional[str] = None
    ALIYUN_ACCESS_KEY_SECRET: Optional[str] = None
    ALIYUN_SMS_SIGN_NAME: str = "叉车安全监控"
    ALIYUN_SMS_REGION: str = "cn-hangzhou"

    # 短信配置 - 腾讯云
    TENCENT_SECRET_ID: Optional[str] = None
    TENCENT_SECRET_KEY: Optional[str] = None
    TENCENT_SMS_APP_ID: Optional[str] = None
    TENCENT_SMS_SIGN_NAME: str = "叉车安全监控"

    # 邮件配置
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USER: Optional[str] = None
    SMTP_PASSWORD: Optional[str] = None
    SMTP_FROM_EMAIL: str = "noreply@forklift-safety.com"
    SMTP_FROM_NAME: str = "叉车安全监控TP_USE_TLS: bool = True

    # 企业微信配置
    WECHAT_CORP_ID: Optional[str] = None
    WECHAT_CORP_SECRET: Optional[str] = None
    WECHAT_AGENT_ID: Optional[str] = None
    WECHAT_WEBHOOK_URL: Optional[str] = None

    # 钉钉配置
    DINGTALK_APP_KEY: Optional[str] = None
    DINGTALK_APP_SECRET: Optional[str] = None
    DINGTALK_WEBHOOK_URL: Optional[str] = None
    DINGTALK_WEBHOOK_SECRET: Optional[str] = None

    # 通知限流配置
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_MAX_PER_MINUTE: int = 10  # 每分钟最多发送次数
    RATE_LIMIT_MAX_PER_HOUR: int = 100   # 每小时最多发送次数

    # 去重配置
    DEDUP_ENABLED: bool = True
    DEDUP_WINDOW_SECONDS: int = 300  # 5分钟内相同通知去重

    # 重试配置
    MAX_RETRY_ATTEMPTS: int = 3
    RETRY_DELAY_SECONDS: int = 60

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = NotificationSettings()
