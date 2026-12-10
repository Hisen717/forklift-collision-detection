from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime
from ..service import notification_service
from ..rules import SeverityLevel


router = APIRouter(prefix="/api/notifications", tags=["notifications"])


class SendNotificationRequest(BaseModel):
    """发送通知请求"""
    user_id: int = Field(..., description="用户ID")
    channel: str = Field(..., description="通知渠道: sms/email/wechat/dingtalk")
    title: str = Field(..., description="通知标题")
    message: str = Field(..., description="通知内容")
    data: Optional[Dict[str, Any]] = Field(None, description="额外数据")


class SendNotificationResponse(BaseModel):
    """发送通知响应"""
    success: bool
    message: Optional[str] = None


class CollisionEventRequest(BaseModel):
    """碰撞事件请求"""
    user_id: int = Field(..., description="用户ID")
    collision_id: int = Field(..., description="碰撞ID")
    severity: str = Field(..., description="严重程度: low/medium/high/critical")
    location: str = Field(..., description="发生地点")
    forklift_id: str = Field(..., description="叉车编号")
    description: str = Field(..., description="详细描述")
    time: Optional[str] = Field(None, description="发生时间")
    casualties: Optional[str] = Field(None, description="人员伤亡情况")
    dashboard_url: Optional[str] = Field(None, description="仪表盘链接")


class CollisionEventResponse(BaseModel):
    """碰撞事件响应"""
    success: bool
    message: str
    matched_rules: List[str]
    notifications_sent: List[Dict[str, str]]
    notifications_failed: List[Dict[str, Any]]


class RuleRequest(BaseModel):
    """规则请求"""
    rule_id: str
    name: str
    enabled: bool = True
    priority: int = 0


class RuleResponse(BaseModel):
    """规则响应"""
    rule_id: str
    name: str
    enabled: bool
    priority: int


@router.post("/send", response_model=SendNotificationResponse)
async def send_notification(request: SendNotificationRequest):
    """
    发送单个通知

    发送指定渠道的通知给指定用户
    """
    success, error = notification_service.send_notification(
        user_id=request.user_id,
        channel=request.channel,
        title=request.title,
        message=request.message,
        data=request.data
    )

    return SendNotificationResponse(
        success=success,
        message=error if not success else "发送成功"
    )


@router.post("/collision-event", response_model=CollisionEventResponse)
async def process_collision_event(request: CollisionEventRequest):
    """
    处理碰撞事件

    根据配置的规则自动发送通知到相应渠道
    """
    event = {
        "user_id": request.user_id,
        "collision_id": request.collision_id,
        "severity": request.severity,
        "location": request.location,
        "forklift_id": request.forklift_id,
        "description": request.description,
        "time": request.time or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "casualties": request.casualties,
        "dashboard_url": request.dashboard_url or "http://localhost:3000/dashboard",
        "title": f"叉车碰撞报警 - {request.location}",
        "message": request.description,
        # 邮件模板数据
        "email_type": "collision_alert",
        "email_data": {
            "time": request.time or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "location": request.location,
            "severity": request.severity,
            "forklift_id": request.forklift_id,
            "casualties": request.casualties,
            "description": request.description,
            "dashboard_url": request.dashboard_url or "http://localhost:3000/dashboard"
        },
        # 短信模板数据
        "template_name": "collision_alert",
        "template_params": {
            "location": request.location,
            "time": request.time or datetime.now().strftime("%H:%M"),
            "severity": request.severity
        }
    }

    result = notification_service.process_collision_event(event)

    return CollisionEventResponse(**result)


@router.get("/rules", response_model=List[RuleResponse])
async def list_rules():
    """
    获取所有通知规则

    返回当前配置的所有通知规则列表
    """
    rules = []
    for rule in notification_service.engine.rules:
        rules.append(RuleResponse(
            rule_id=rule.rule_id,
            name=rule.name,
            enabled=rule.enabled,
            priority=rule.priority
        ))
    return rules


@router.put("/rules/{rule_id}/toggle")
async def toggle_rule(rule_id: str):
    """
    启用/禁用规则

    切换指定规则的启用状态
    """
    rule = notification_service.engine.get_rule(rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail="规则不存在")

    rule.enabled = not rule.enabled

    return {
        "success": True,
        "rule_id": rule_id,
        "enabled": rule.enabled
    }


@router.get("/health")
async def health_check():
    """
    健康检查

    检查通知服务各渠道的状态
    """
    channels_status = {
        "sms": notification_service.sms_channel is not None,
        "email": notification_service.email_channel is not None,
        "wechat": notification_service.wechat_channel is not None,
        "dingtalk": notification_service.dingtalk_channel is not None
    }

    return {
        "status": "healthy",
        "channels": channels_status,
        "rules_count": len(notification_service.engine.rules)
    }


@router.post("/test/{channel}")
async def test_channel(channel: str, recipient: str):
    """
    测试通知渠道

    发送测试消息到指定渠道
    """
    if channel not in ["sms", "email", "wechat", "dingtalk"]:
        raise HTTPException(status_code=400, detail="不支持的渠道")

    test_data = {
        "phone_number": recipient if channel == "sms" else None,
        "email": recipient if channel == "email" else None,
        "user_ids": recipient if channel in ["wechat", "dingtalk"] else None,
        "use_webhook": True,
        "template_name": "collision_alert",
        "template_params": {
            "location": "测试区域",
            "time": datetime.now().strftime("%H:%M"),
            "severity": "测试"
        },
        "email_type": "collision_alert",
        "email_data": {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "location": "测试区域",
            "severity": "测试",
            "forklift_id": "TEST-001",
            "description": "这是一条测试通知",
            "dashboard_url": "http://localhost:3000/dashboard"
        }
    }

    success, error = notification_service.send_notification(
        user_id=0,
        channel=channel,
        title="测试通知",
        message="这是一条测试通知，用于验证通知渠道是否正常工作。",
        data=test_data
    )

    if not success:
        raise HTTPException(status_code=500, detail=error)

    return {
        "success": True,
        "message": f"{channel}渠道测试成功"
    }
