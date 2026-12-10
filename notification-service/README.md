# 通知服务 (Notification Service)

多渠道通知与报警系统，支持短信、邮件、企业微信、钉钉等多种通知方式。

## 功能特性

- **多渠道支持**
  - 短信通知（阿里云/腾讯云）
  - 邮件通知（SMTP）
  - 企业微信（应用消息/群机器人）
  - 钉钉（工作通知/群机器人）

- **智能规则引擎**
  - 基于严重程度的通知规则
  - 基于时间的通知规则
  - 基于位置的通知规则
  - 自定义规则扩展

- **可靠性保障**
  - 通知去重机制
  - 限流保护
  - 失败重试
  - 送达确认

- **模板管理**
  - 短信模板
  - 邮件HTML模板
  - 消息格式化

## 目录结构

```
notification-service/
├── channels/           # 通知渠道实现
│   ├── sms.py         # 短信渠道
│   ├── email.py       # 邮件渠道
│   ├── wechat.py      # 企业微信渠道
│   └── dingtalk.py    # 钉钉渠道
├── rules/             # 通知规则引擎
│   └── engine.py      # 规则引擎实现
├── templates/         # 通知模板
│   ├── sms_templates.py
│   └── email_templates.py
├── api/               # REST API
│   └── routes.py
├── core/              # 核心功能
│   ├── config.py      # 配置管理
│   ├── deduplicator.py # 去重器
│   └── rate_limiter.py # 限流器
├── service.py         # 主服务
├── requirements.txt   # 依赖
└── .env.example       # 配置示例
```

## 安装

```bash
cd notification-service
pip install -r requirements.txt
```

## 配置

复制 `.env.example` 到 `.env` 并填写配置：

```bash
cp .env.example .env
```

### 短信配置

**阿里云短信**
```env
ALIYUN_ACCESS_KEY_ID=your_key
ALIYUN_ACCESS_KEY_SECRET=your_secret
ALIYUN_SMS_SIGN_NAME=叉车安全监控
```

**腾讯云短信**
```env
TENCENT_SECRET_ID=your_id
TENCENT_SECRET_KEY=your_key
TENCENT_SMS_APP_ID=your_app_id
```

### 邮件配置

```env
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=maintainer@example.com
SMTP_PASSWORD=your_password
```

### 企业微信配置

```env
WECHAT_CORP_ID=your_corp_id
WECHAT_CORP_SECRET=your_secret
WECHAT_AGENT_ID=your_agent_id
# 或使用群机器人
WECHAT_WEBHOOK_URL=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxx
```

### 钉钉配置

```env
DINGTALK_APP_KEY=your_key
DINGTALK_APP_SECRET=your_secret
# 或使用群机器人
DINGTALK_WEBHOOK_URL=https://oapi.dingtalk.com/robot/send?access_token=xxx
DINGTALK_WEBHOOK_SECRET=your_secret
```

## 使用方法

### 1. 集成到FastAPI应用

```python
from fastapi import FastAPI
from notification_service import router

app = FastAPI()
app.include_router(router)
```

### 2. 发送单个通知

```python
from notification_service import notification_service

success, error = notification_service.send_notification(
    user_id=1,
    channel="sms",
    title="碰撞报警",
    message="叉车在A区发生碰撞",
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
```

### 3. 处理碰撞事件（自动触发规则）

```python
from notification_service import notification_service

event = {
    "user_id": 1,
    "collision_id": 123,
    "severity": "high",
    "location": "A区仓库",
    "forklift_id": "FK-001",
    "description": "叉车与货架发生碰撞",
    "time": "2024-03-03 14:30:00",
    "dashboard_url": "http://localhost:3000/dashboard"
}

result = notification_service.process_collision_event(event)
```

### 4. API调用

**发送通知**
```bash
curl -X POST http://localhost:8000/api/notifications/send \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1,
    "channel": "email",
    "title": "碰撞报警",
    "message": "叉车在A区发生碰撞",
    "data": {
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
  }'
```

**处理碰撞事件**
```bash
curl -X POST http://localhost:8000/api/notifications/collision-event \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1,
    "collision_id": 123,
    "severity": "high",
    "location": "A区仓库",
    "forklift_id": "FK-001",
    "description": "叉车与货架发生碰撞"
  }'
```

**查看规则列表**
```bash
curl http://localhost:8000/api/notifications/rules
```

**测试渠道**
```bash
curl -X POST http://localhost:8000/api/notifications/test/email?recipient=user@example.com
```

## 通知规则

系统预定义了以下规则：

1. **严重碰撞** (priority: 100)
   - 触发条件：severity >= critical
   - 通知渠道：短信 + 邮件 + 企业微信 + 钉钉
   - 接收人：所有人

2. **高危碰撞** (priority: 80)
   - 触发条件：severity >= high
   - 通知渠道：短信 + 企业微信
   - 接收人：安全负责人

3. **中等碰撞** (priority: 50)
   - 触发条件：severity >= medium
   - 通知渠道：邮件 + 企业微信
   - 接收人：安全团队

4. **夜间碰撞** (priority: 90)
   - 触发条件：22:00 - 06:00
   - 通知渠道：短信 + 企业微信
   - 接收人：值班人员

### 自定义规则

```python
from notification_service.rules import SeverityBasedRule, SeverityLevel
from notification_service import notification_service

# 创建自定义规则
rule = SeverityBasedRule(
    rule_id="custom_rule",
    name="自定义规则",
    min_severity=SeverityLevel.MEDIUM,
    channels=["email", "wechat"],
    recipients={
        "email": ["admin@example.com"],
        "wechat": ["user1", "user2"]
    },
    priority=60
)

# 添加到引擎
notification_service.engine.add_rule(rule)
```

## 去重和限流

### 去重机制
- 基于 Redis 实现
- 默认去重窗口：5分钟
- 相同用户、渠道、标题、内容的通知会被去重

### 限流机制
- 基于 Redis 实现
- 默认限制：每分钟10次，每小时100次
- 按用户和渠道分别限流

## 与后端集成

在 `backend/app/main.py` 中集成：

```python
from notification_service import router as notification_router

app.include_router(notification_router)
```

在碰撞检测后自动发送通知：

```python
from notification_service import notification_service

# 检测到碰撞后
collision = create_collision(...)

# 触发通知
event = {
    "user_id": collision.user_id,
    "collision_id": collision.id,
    "severity": collision.severity,
    "location": collision.location,
    "forklift_id": collision.forklift_id,
    "description": collision.description,
    "time": collision.created_at.strftime("%Y-%m-%d %H:%M:%S")
}

notification_service.process_collision_event(event)
```

## 短信模板申请

### 阿里云
1. 登录阿里云控制台
2. 进入短信服务
3. 申请签名和模板
4. 将模板CODE填入 `templates/sms_templates.py`

### 腾讯云
1. 登录腾讯云控制台
2. 进入短信服务
3. 申请签名和模板
4. 将模板ID填入 `templates/sms_templates.py`

## 监控和日志

- 所有通知发送都会记录到数据库
- 可通过 `/api/notifications/health` 检查服务状态
- 失败的通知会记录错误信息

## 注意事项

1. **Redis依赖**：去重和限流功能需要Redis，如果Redis不可用，这些功能会自动禁用
2. **短信费用**：短信发送会产生费用，请注意控制发送频率
3. **邮件限制**：某些邮件服务商有发送频率限制
4. **Webhook限制**：企业微信和钉钉的群机器人有频率限制

## 故障排查

### 短信发送失败
- 检查AccessKey配置是否正确
- 检查短信模板是否已审核通过
- 检查手机号格式是否正确
- 检查账户余额是否充足

### 邮件发送失败
- 检查SMTP配置是否正确
- 检查是否开启了SMTP服务
- 检查是否需要应用专用密码（如Gmail）
- 检查防火墙是否阻止了SMTP端口

### 企业微信/钉钉发送失败
- 检查Webhook URL是否正确
- 检查是否配置了签名密钥
- 检查是否超过了频率限制
- 检查机器人是否被禁用

## License

MIT
