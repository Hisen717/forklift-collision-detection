from datetime import datetime, timedelta
from typing import Optional, List
from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status, Request
from fastapi.security import OAuth2PasswordBearer, APIKeyHeader
from sqlalchemy.orm import Session
from .config import settings
from .database import get_db
import secrets
import hashlib

# 密码加密上下文
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# OAuth2密码流
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")

# API Key认证
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """验证密码"""
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """生成密码哈希"""
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """创建访问令牌"""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt


def create_refresh_token(data: dict) -> str:
    """创建刷新令牌"""
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt


def decode_token(token: str) -> dict:
    """解码令牌"""
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        return payload
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的认证凭证",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db)
):
    """获取当前用户"""
    from ..models.user import User

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无法验证凭证",
        headers={"WWW-Authenticate": "Bearer"},
    )

    payload = decode_token(token)
    user_id: str = payload.get("sub")
    if user_id is None:
        raise credentials_exception

    user = db.query(User).filter(User.id == int(user_id)).first()
    if user is None:
        raise credentials_exception

    return user


async def get_current_active_user(current_user = Depends(get_current_user)):
    """获取当前活跃用户"""
    if not current_user.is_active:
        raise HTTPException(status_code=400, detail="用户已被禁用")
    return current_user


async def get_current_user_from_token(token: str, db: Session = None):
    """
    从token获取用户（用于WebSocket认证）

    Args:
        token: JWT token
        db: 数据库会话（可选）

    Returns:
        用户对象
    """
    from ..models.user import User
    from .database import SessionLocal

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无法验证凭证",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = decode_token(token)
        user_id: str = payload.get("sub")
        if user_id is None:
            raise credentials_exception

        # 如果没有提供db会话，创建一个新的
        if db is None:
            db = SessionLocal()
            try:
                user = db.query(User).filter(User.id == int(user_id)).first()
            finally:
                db.close()
        else:
            user = db.query(User).filter(User.id == int(user_id)).first()

        if user is None or not user.is_active:
            raise credentials_exception

        return user
    except JWTError:
        raise credentials_exception


def require_role(allowed_roles: list):
    """角色权限装饰器"""
    async def role_checker(current_user = Depends(get_current_active_user)):
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="权限不足"
            )
        return current_user
    return role_checker


# ==================== API Key认证 ====================

def generate_api_key() -> tuple[str, str]:
    """
    生成API密钥
    :return: (原始密钥, 哈希后的密钥)
    """
    api_key = secrets.token_urlsafe(32)
    hashed_key = hashlib.sha256(api_key.encode()).hexdigest()
    return api_key, hashed_key


def verify_api_key(api_key: str, hashed_key: str) -> bool:
    """验证API密钥"""
    return hashlib.sha256(api_key.encode()).hexdigest() == hashed_key


async def get_api_key_user(
    api_key: str = Depends(api_key_header),
    db: Session = Depends(get_db)
):
    """通过API Key获取用户"""
    if not api_key:
        return None

    from ..models.user import User

    hashed_key = hashlib.sha256(api_key.encode()).hexdigest()
    user = db.query(User).filter(User.api_key == hashed_key).first()

    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的API密钥"
        )

    return user


async def get_current_user_flexible(
    request: Request,
    token: Optional[str] = Depends(oauth2_scheme),
    api_key: Optional[str] = Depends(api_key_header),
    db: Session = Depends(get_db)
):
    """
    灵活的用户认证：支持JWT Token或API Key
    优先使用JWT Token，如果不存在则尝试API Key
    """
    # 尝试JWT认证
    if token:
        try:
            return await get_current_user(token, db)
        except HTTPException:
            pass

    # 尝试API Key认证
    if api_key:
        user = await get_api_key_user(api_key, db)
        if user:
            # 记录API访问日志
            from ...security.audit import audit_logger
            audit_logger.log_api_access(
                user_id=user.id,
                username=user.username,
                ip_address=request.client.host,
                endpoint=request.url.path,
                method=request.method,
                status_code=200
            )
            return user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="需要认证",
        headers={"WWW-Authenticate": "Bearer"},
    )


# ==================== RBAC增强 ====================

class Permission:
    """权限定义"""
    # 用户管理
    USER_READ = "user:read"
    USER_WRITE = "user:write"
    USER_DELETE = "user:delete"

    # 视频管理
    VIDEO_READ = "video:read"
    VIDEO_WRITE = "video:write"
    VIDEO_DELETE = "video:delete"

    # 碰撞事件
    COLLISION_READ = "collision:read"
    COLLISION_WRITE = "collision:write"

    # 系统配置
    CONFIG_READ = "config:read"
    CONFIG_WRITE = "config:write"

    # 审计日志
    AUDIT_READ = "audit:read"


# 角色权限映射
ROLE_PERMISSIONS = {
    "admin": [
        Permission.USER_READ, Permission.USER_WRITE, Permission.USER_DELETE,
        Permission.VIDEO_READ, Permission.VIDEO_WRITE, Permission.VIDEO_DELETE,
        Permission.COLLISION_READ, Permission.COLLISION_WRITE,
        Permission.CONFIG_READ, Permission.CONFIG_WRITE,
        Permission.AUDIT_READ,
    ],
    "operator": [
        Permission.USER_READ,
        Permission.VIDEO_READ, Permission.VIDEO_WRITE,
        Permission.COLLISION_READ, Permission.COLLISION_WRITE,
        Permission.CONFIG_READ,
    ],
    "viewer": [
        Permission.USER_READ,
        Permission.VIDEO_READ,
        Permission.COLLISION_READ,
        Permission.CONFIG_READ,
    ],
}


def has_permission(user_role: str, required_permission: str) -> bool:
    """检查用户角色是否具有指定权限"""
    permissions = ROLE_PERMISSIONS.get(user_role, [])
    return required_permission in permissions


def require_permission(required_permission: str):
    """权限检查装饰器"""
    async def permission_checker(current_user = Depends(get_current_active_user)):
        if not has_permission(current_user.role, required_permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"缺少权限: {required_permission}"
            )
        return current_user
    return permission_checker


def require_permissions(required_permissions: List[str]):
    """多权限检查装饰器（需要全部满足）"""
    async def permission_checker(current_user = Depends(get_current_active_user)):
        for perm in required_permissions:
            if not has_permission(current_user.role, perm):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"缺少权限: {perm}"
                )
        return current_user
    return permission_checker


# ==================== 审计日志集成 ====================

def log_security_event(
    event_type: str,
    user_id: Optional[int],
    username: Optional[str],
    ip_address: str,
    details: dict = None
):
    """记录安全事件"""
    try:
        from ...security.audit import audit_logger, AuditEventType

        # 映射事件类型
        event_map = {
            "login": AuditEventType.LOGIN,
            "logout": AuditEventType.LOGOUT,
            "permission_denied": AuditEventType.SYSTEM_ERROR,
        }

        audit_logger.log_event(
            event_type=event_map.get(event_type, AuditEventType.SYSTEM_ERROR),
            user_id=user_id,
            username=username,
            ip_address=ip_address,
            details=details
        )
    except Exception as e:
        # 审计日志失败不应影响主流程
        print(f"审计日志记录失败: {e}")
