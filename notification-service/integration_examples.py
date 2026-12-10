"""
通知服务集成示例

演示如何将notification-service集成到主应用中
"""

# 方法1: 在main.py中集成API路由
# =====================================

# 在 backend/app/main.py 中添加：
"""
from notification_service import router as notification_router

# 注册通知服务路由
app.include_router(notification_router)
"""


# 方法2: 在碰撞检测后自动发送通知
# =====================================

# 在 backend/app/api/v1/collisions.py 中：
"""
from notification_service import notification_service

@router.post("/", response_model=CollisionResponse)
async def create_collision(
    collision: CollisionCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    # 创建碰撞记录
    db_collision = Collision(**collision.dict())
    db.add(db_collision)
    db.commit()
    db.refresh(db_collision)

    # 触发通知
    event = {
        "user_id": current_user.id,
        "collision_id": db_collision.id,
        "severity": db_collision.severity,
        "location": db_collision.location,
        "forklift_id": db_collision.forklift_id,
        "description": db_collision.description,
        "time": db_collision.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        "dashboard_url": f"http://localhost:3000/collisions/{db_collision.id}"
    }

    # 异步发送通知（不阻塞主流程）
    import asyncio
    asyncio.create_task(
        asyncio.to_thread(
            notification_service.process_collision_event,
            event
        )
    )

    return db_collision
"""


# 方法3: 手动发送通知
# =====================================

# 发送短信通知
"""
from notification_service import notification_service

success, error = notification_service.send_notification(
    user_id=1,
    channel="sms",
    title="碰撞报警",
    message="叉车FK-001在A区发生碰撞",
    data={
        "phone_number": "13800138000",
        "template_name": "collision_alert",
        "template_params": {
            "location": "A区",
            "time": "14:30",
            "severity": "高"
        }
    }
)

if not success:
    print(f"发送失败: {error}")
"""

# 发送邮件通知
"""
success, error = notification_service.send_notification(
    user_id=1,
    channel="email",
    title="碰撞报警",
    message="叉车FK-001在A区发生碰撞",
    data={
        "email": "user@example.com",
        "email_type": "collision_alert",
        "email_data": {
            "time": "2024-03-03 14:30:00",
            "location": "A区仓库",
            "severity": "高",
            "forklift_id": "FK-001",
            "description": "叉车与货架发生碰撞",
            "dashboard_url": "http://localhost:3000/dashboard"
        }
    }
)
"""

# 发送企业微信通知
"""
success, error = notification_service.send_notification(
    user_id=1,
    channel="wechat",
    title="碰撞报警",
    message="叉车FK-001在A区发生碰撞，请立即处理！",
    data={
        "use_webhook": True  # 使用群机器人
    }
)
"""


# 方法4: 自定义通知规则
# =====================================

"""
from notification_service.rules import SeverityBasedRule, SeverityLevel, TimeBasedRule
from notification_service import notification_service
from datetime import time

# 创建基于严重程度的规则
severity_rule = SeverityBasedRule(
    rule_id="warehouse_a_high",
    name="A仓库高危碰撞",
    min_severity=SeverityLevel.HIGH,
    channels=["sms", "email", "wechat"],
    recipients={
        "sms": ["13800138000", "13900139000"],
        "email": ["manager@example.com"],
        "wechat": ["user1", "user2"]
    },
    priority=85
)

# 创建基于时间的规则
night_rule = TimeBasedRule(
    rule_id="night_shift",
    name="夜班通知",
    start_time=time(20, 0),
    end_time=time(8, 0),
    channels=["sms", "wechat"],
    recipients={
        "sms": ["13800138000"],
        "wechat": ["night_duty"]
    },
    priority=95
)

# 添加规则到引擎
notification_service.engine.add_rule(severity_rule)
notification_service.engine.add_rule(night_rule)

# 启用/禁用规则
rule = notification_service.engine.get_rule("warehouse_a_high")
rule.enabled = False  # 禁用规则
"""


# 方法5: 批量通知
# =====================================

"""
from notification_service import notification_service

# 批量发送通知给多个用户
users = [
    {"id": 1, "phone": "13800138000", "email": "user1@example.com"},
    {"id": 2, "phone": "13900139000", "email": "user2@example.com"},
]

for user in users:
    # 发送短信
    notification_service.send_notification(
        user_id=user["id"],
        channel="sms",
        title="系统维护通知",
        message="系统将于今晚22:00进行维护",
        data={
            "phone_number": user["phone"],
            "template_name": "system_alert",
            "template_params": {
                "system": "叉车监控系统",
                "error": "计划维护"
            }
        }
    )

    # 发送邮件
    notification_service.send_notification(
        user_id=user["id"],
        channel="email",
        title="系统维护通知",
        message="系统将于今晚22:00进行维护，预计持续2小时",
        data={
            "email": user["email"],
            "email_type": "system_alert",
            "email_data": {
                "system": "叉车监控系统",
                "time": "2024-03-03 22:00:00",
                "error": "计划维护，预计持续2小时"
            }
        }
    )
"""


# 方法6: 定时任务发送通知
# =====================================

"""
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from notification_service import notification_service

scheduler = AsyncIOScheduler()

def send_daily_report():
    # 发送每日报告
    notification_service.send_notification(
        user_id=1,
        channel="email",
        title="每日安全报告",
        message="今日碰撞事件统计...",
        data={
            "email": "admin@example.com",
            "email_type": "system_alert",
            "email_data": {
                "system": "叉车监控系统",
                "time": datetime.now().strftime("%Y-%m-%d"),
                "error": "今日共检测到3起碰撞事件"
            }
        }
    )

# 每天早上9点发送报告
scheduler.add_job(send_daily_report, 'cron', hour=9, minute=0)
scheduler.start()
"""


# 方法7: WebSocket实时通知
# =====================================

"""
from fastapi import WebSocket
from notification_service import notification_service

@app.websocket("/ws/notifications/{user_id}")
async def websocket_notifications(websocket: WebSocket, user_id: int):
    await websocket.accept()

    try:
        while True:
            # 接收消息
            data = await websocket.receive_json()

            # 处理碰撞事件
            if data.get("type") == "collision":
                event = data.get("event")
                result = notification_service.process_collision_event(event)

                # 发送结果
                await websocket.send_json({
                    "type": "notification_result",
                    "result": result
                })

    except Exception as e:
        print(f"WebSocket错误: {e}")
    finally:
        await websocket.close()
"""
