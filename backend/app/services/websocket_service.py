"""WebSocket实时推送服务"""
from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict, List, Set
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class ConnectionManager:
    """WebSocket连接管理器"""

    def __init__(self):
        # 存储所有活跃连接: {user_id: [websocket1, websocket2, ...]}
        self.active_connections: Dict[int, List[WebSocket]] = {}
        # 订阅主题: {topic: {user_id1, user_id2, ...}}
        self.subscriptions: Dict[str, Set[int]] = {}

    async def connect(self, websocket: WebSocket, user_id: int):
        """
        接受WebSocket连接

        Args:
            websocket: WebSocket连接
            user_id: 用户ID
        """
        await websocket.accept()
        if user_id not in self.active_connections:
            self.active_connections[user_id] = []
        self.active_connections[user_id].append(websocket)
        logger.info(f"用户 {user_id} 建立WebSocket连接")

    def disconnect(self, websocket: WebSocket, user_id: int):
        """
        断开WebSocket连接

        Args:
            websocket: WebSocket连接
            user_id: 用户ID
        """
        if user_id in self.active_connections:
            if websocket in self.active_connections[user_id]:
                self.active_connections[user_id].remove(websocket)
            if not self.active_connections[user_id]:
                del self.active_connections[user_id]
        logger.info(f"用户 {user_id} 断开WebSocket连接")

    async def send_personal_message(self, message: dict, user_id: int):
        """
        发送个人消息

        Args:
            message: 消息内容
            user_id: 用户ID
        """
        if user_id in self.active_connections:
            disconnected = []
            for connection in self.active_connections[user_id]:
                try:
                    await connection.send_json(message)
                except Exception as e:
                    logger.error(f"发送消息失败: {e}")
                    disconnected.append(connection)

            # 清理断开的连接
            for conn in disconnected:
                self.disconnect(conn, user_id)

    async def broadcast(self, message: dict):
        """
        广播消息给所有连接

        Args:
            message: 消息内容
        """
        for user_id in list(self.active_connections.keys()):
            await self.send_personal_message(message, user_id)

    async def subscribe(self, user_id: int, topic: str):
        """
        订阅主题

        Args:
            user_id: 用户ID
            topic: 主题名称
        """
        if topic not in self.subscriptions:
            self.subscriptions[topic] = set()
        self.subscriptions[topic].add(user_id)
        logger.info(f"用户 {user_id} 订阅主题: {topic}")

    async def unsubscribe(self, user_id: int, topic: str):
        """
        取消订阅主题

        Args:
            user_id: 用户ID
            topic: 主题名称
        """
        if topic in self.subscriptions:
            self.subscriptions[topic].discard(user_id)
            if not self.subscriptions[topic]:
                del self.subscriptions[topic]
        logger.info(f"用户 {user_id} 取消订阅主题: {topic}")

    async def publish_to_topic(self, topic: str, message: dict):
        """
        发布消息到主题

        Args:
            topic: 主题名称
            message: 消息内容
        """
        if topic in self.subscriptions:
            for user_id in self.subscriptions[topic]:
                await self.send_personal_message(message, user_id)

    def get_active_users(self) -> List[int]:
        """获取所有活跃用户ID"""
        return list(self.active_connections.keys())

    def get_connection_count(self) -> int:
        """获取总连接数"""
        return sum(len(conns) for conns in self.active_connections.values())


class WebSocketManager:
    """WebSocket管理器 - 业务层封装"""

    def __init__(self):
        self.manager = ConnectionManager()

    async def handle_connection(self, websocket: WebSocket, user_id: int):
        """
        处理WebSocket连接

        Args:
            websocket: WebSocket连接
            user_id: 用户ID
        """
        await self.manager.connect(websocket, user_id)
        try:
            # 发送欢迎消息
            await self.manager.send_personal_message({
                "type": "connection",
                "message": "连接成功",
                "timestamp": datetime.now().isoformat()
            }, user_id)

            # 监听消息
            while True:
                data = await websocket.receive_text()
                await self._handle_message(data, user_id)

        except WebSocketDisconnect:
            self.manager.disconnect(websocket, user_id)
        except Exception as e:
            logger.error(f"WebSocket错误: {e}")
            self.manager.disconnect(websocket, user_id)

    async def _handle_message(self, data: str, user_id: int):
        """
        处理接收到的消息

        Args:
            data: 消息数据
            user_id: 用户ID
        """
        try:
            message = json.loads(data)
            msg_type = message.get("type")

            if msg_type == "subscribe":
                topic = message.get("topic")
                await self.manager.subscribe(user_id, topic)
                await self.manager.send_personal_message({
                    "type": "subscribed",
                    "topic": topic,
                    "timestamp": datetime.now().isoformat()
                }, user_id)

            elif msg_type == "unsubscribe":
                topic = message.get("topic")
                await self.manager.unsubscribe(user_id, topic)
                await self.manager.send_personal_message({
                    "type": "unsubscribed",
                    "topic": topic,
                    "timestamp": datetime.now().isoformat()
                }, user_id)

            elif msg_type == "ping":
                await self.manager.send_personal_message({
                    "type": "pong",
                    "timestamp": datetime.now().isoformat()
                }, user_id)

        except json.JSONDecodeError:
            logger.error(f"无效的JSON消息: {data}")

    async def notify_collision(self, collision_data: dict):
        """
        通知碰撞事件

        Args:
            collision_data: 碰撞数据
        """
        message = {
            "type": "collision",
            "data": collision_data,
            "timestamp": datetime.now().isoformat()
        }
        await self.manager.publish_to_topic("collisions", message)

    async def notify_video_processed(self, video_data: dict):
        """
        通知视频处理完成

        Args:
            video_data: 视频数据
        """
        message = {
            "type": "video_processed",
            "data": video_data,
            "timestamp": datetime.now().isoformat()
        }
        await self.manager.broadcast(message)

    async def notify_system_alert(self, alert_data: dict):
        """
        通知系统告警

        Args:
            alert_data: 告警数据
        """
        message = {
            "type": "system_alert",
            "data": alert_data,
            "timestamp": datetime.now().isoformat()
        }
        await self.manager.broadcast(message)


# 全局WebSocket管理器实例
websocket_manager = WebSocketManager()
