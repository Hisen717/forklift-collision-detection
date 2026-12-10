"""
审计日志模块
记录系统访问和操作日志
"""
import json
import logging
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path
from enum import Enum


class AuditEventType(Enum):
    """审计事件类型"""
    LOGIN = "login"
    LOGOUT = "logout"
    API_ACCESS = "api_access"
    VIDEO_ACCESS = "video_access"
    VIDEO_UPLOAD = "video_upload"
    VIDEO_DELETE = "video_delete"
    CONFIG_CHANGE = "config_change"
    USER_CREATE = "user_create"
    USER_UPDATE = "user_update"
    USER_DELETE = "user_delete"
    PERMISSION_CHANGE = "permission_change"
    DATA_EXPORT = "data_export"
    ALERT_TRIGGER = "alert_trigger"
    SYSTEM_ERROR = "system_error"


class AuditLogger:
    """审计日志记录器"""

    def __init__(self, log_dir: str = "logs/audit"):
        """
        初始化审计日志记录器
        :param log_dir: 日志目录
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # 配置日志记录器
        self.logger = logging.getLogger("audit")
        self.logger.setLevel(logging.INFO)

        # 文件处理器 - 按日期分割
        log_file = self.log_dir / f"audit_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)

        # JSON格式化器
        formatter = logging.Formatter('%(message)s')
        file_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)

    def log_event(
        self,
        event_type: AuditEventType,
        user_id: Optional[int] = None,
        username: Optional[str] = None,
        ip_address: Optional[str] = None,
        resource: Optional[str] = None,
        action: Optional[str] = None,
        result: str = "success",
        details: Optional[Dict[str, Any]] = None
    ):
        """
        记录审计事件
        :param event_type: 事件类型
        :param user_id: 用户ID
        :param username: 用户名
        :param ip_address: IP地址
        :param resource: 资源标识
        :param action: 操作动作
        :param result: 操作结果 (success/failure)
        :param details: 详细信息
        """
        audit_record = {
            "timestamp": datetime.utcnow().isoformat(),
            "event_type": event_type.value,
            "user_id": user_id,
            "username": username,
            "ip_address": ip_address,
            "resource": resource,
            "action": action,
            "result": result,
            "details": details or {}
        }

        self.logger.info(json.dumps(audit_record, ensure_ascii=False))

    def log_login(self, user_id: int, username: str, ip_address: str, success: bool):
        """记录登录事件"""
        self.log_event(
            event_type=AuditEventType.LOGIN,
            user_id=user_id,
            username=username,
            ip_address=ip_address,
            result="success" if success else "failure"
        )

    def log_api_access(
        self,
        user_id: int,
        username: str,
        ip_address: str,
        endpoint: str,
        method: str,
        status_code: int
    ):
        """记录API访问"""
        self.log_event(
            event_type=AuditEventType.API_ACCESS,
            user_id=user_id,
            username=username,
            ip_address=ip_address,
            resource=endpoint,
            action=method,
            result="success" if 200 <= status_code < 400 else "failure",
            details={"status_code": status_code}
        )

    def log_video_access(
        self,
        user_id: int,
        username: str,
        video_id: str,
        action: str
    ):
        """记录视频访问"""
        self.log_event(
            event_type=AuditEventType.VIDEO_ACCESS,
            user_id=user_id,
            username=username,
            resource=f"video:{video_id}",
            action=action
        )

    def log_data_export(
        self,
        user_id: int,
        username: str,
        data_type: str,
        record_count: int
    ):
        """记录数据导出"""
        self.log_event(
            event_type=AuditEventType.DATA_EXPORT,
            user_id=user_id,
            username=username,
            action="export",
            details={
                "data_type": data_type,
                "record_count": record_count
            }
        )

    def log_config_change(
        self,
        user_id: int,
        username: str,
        config_key: str,
        old_value: Any,
        new_value: Any
    ):
        """记录配置变更"""
        self.log_event(
            event_type=AuditEventType.CONFIG_CHANGE,
            user_id=user_id,
            username=username,
            resource=config_key,
            action="update",
            details={
                "old_value": str(old_value),
                "new_value": str(new_value)
            }
        )


# 全局审计日志实例
audit_logger = AuditLogger()
