"""WebSocket路由"""
from fastapi import APIRouter, WebSocket, Depends, status
from ...core.security import get_current_user_from_token
from ...services.websocket_service import websocket_manager
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    token: str = None
):
    """
    WebSocket连接端点

    连接URL: ws://localhost:8000/api/v1/ws?token=<jwt_token>
    """
    # 验证token
    if not token:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    try:
        # 从token获取用户信息
        user = await get_current_user_from_token(token)
        if not user:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        # 处理WebSocket连接
        await websocket_manager.handle_connection(websocket, user.id)

    except Exception as e:
        logger.error(f"WebSocket连接错误: {e}")
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)


@router.get("/stats")
async def get_websocket_stats():
    """获取WebSocket连接统计"""
    return {
        "active_users": websocket_manager.manager.get_active_users(),
        "connection_count": websocket_manager.manager.get_connection_count(),
        "subscriptions": {
            topic: list(users)
            for topic, users in websocket_manager.manager.subscriptions.items()
        }
    }
