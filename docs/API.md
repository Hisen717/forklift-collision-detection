# API 文档

## 基础信息

- **Base URL**: `http://localhost:8000`
- **认证方式**: Bearer Token (JWT)

## 认证接口

### 用户注册
```http
POST /api/v1/auth/register
Content-Type: application/json

{
  "username": "driver001",
  "email": "driver001@example.com",
  "password": "password123",
  "full_name": "张三",
  "phone": "13800138000"
}
```

### 用户登录
```http
POST /api/v1/auth/login
Content-Type: application/x-www-form-urlencoded

username=driver001&password=password123
```

**响应**:
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "refresh_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

### 刷新令牌
```http
POST /api/v1/auth/refresh
Content-Type: application/json

{
  "refresh_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
}
```

## 用户管理

### 获取当前用户信息
```http
GET /api/v1/users/me
Authorization: Bearer {access_token}
```

### 获取用户列表（仅管理员/主管）
```http
GET /api/v1/users?skip=0&limit=20&role=driver
Authorization: Bearer {access_token}
```

### 更新用户信息
```http
PUT /api/v1/users/me
Authorization: Bearer {access_token}
Content-Type: application/json

{
  "full_name": "张三",
  "phone": "13800138000",
  "email": "newemail@example.com"
}
```

## 视频管理

### 上传视频
```http
POST /api/v1/videos/upload
Authorization: Bearer {access_token}
Content-Type: multipart/form-data

file: (binary)
camera_id: 1
```

### 获取视频列表
```http
GET /api/v1/videos?skip=0&limit=20
Authorization: Bearer {access_token}
```

### 获取视频详情
```http
GET /api/v1/videos/{video_id}
Authorization: Bearer {access_token}
```

### 删除视频
```http
DELETE /api/v1/videos/{video_id}
Authorization: Bearer {access_token}
```

## 碰撞事件

### 获取碰撞列表
```http
GET /api/v1/collisions?skip=0&limit=20&severity=high&status=detected
Authorization: Bearer {access_token}
```

**查询参数**:
- `severity`: low | medium | high | critical
- `status`: detected | confirmed | investigating | resolved | false_alarm
- `start_date`: ISO 8601 格式
- `end_date`: ISO 8601 格式

### 获取碰撞详情
```http
GET /api/v1/collisions/{collision_id}
Authorization: Bearer {access_token}
```

### 更新碰撞事件（仅主管/管理员）
```http
PUT /api/v1/collisions/{collision_id}
Authorization: Bearer {access_token}
Content-Type: application/json

{
  "status": "resolved",
  "notes": "已处理",
  "resolution_notes": "加强培训"
}
```

### 获取碰撞统计
```http
GET /api/v1/collisions/statistics/summary
Authorization: Bearer {access_token}
```

**响应**:
```json
{
  "total_collisions": 45,
  "today_collisions": 3,
  "this_week_collisions": 12,
  "this_month_collisions": 28,
  "by_severity": {
    "low": 20,
    "medium": 15,
    "high": 8,
    "critical": 2
  },
  "by_reason": {
    "blind_spot": 15,
    "speeding": 10,
    "pedestrian_sudden": 8
  }
}
```

## 通知管理

### 获取通知列表
```http
GET /api/v1/notifications?skip=0&limit=20&is_read=false
Authorization: Bearer {access_token}
```

### 标记通知为已读
```http
PUT /api/v1/notifications/{notification_id}/read
Authorization: Bearer {access_token}
```

### 标记所有通知为已读
```http
PUT /api/v1/notifications/read-all
Authorization: Bearer {access_token}
```

### 获取未读通知数量
```http
GET /api/v1/notifications/unread-count
Authorization: Bearer {access_token}
```

## 仪表盘

### 主管仪表盘
```http
GET /api/v1/dashboard/supervisor
Authorization: Bearer {access_token}
```

**响应**:
```json
{
  "online_forklifts": 8,
  "total_forklifts": 10,
  "today_collisions": 3,
  "this_week_collisions": 12,
  "recent_collisions": [...],
  "collision_trend": [...],
  "top_risk_drivers": [...],
  "collision_by_severity": {...}
}
```

### 司机仪表盘
```http
GET /api/v1/dashboard/driver/{driver_id}
Authorization: Bearer {access_token}
```

**响应**:
```json
{
  "safety_score": 95,
  "total_collisions": 5,
  "this_month_collisions": 1,
  "safe_driving_days": 30,
  "recent_collisions": [...],
  "safety_rank": 3,
  "total_drivers": 20,
  "improvement_suggestions": [...]
}
```

## 错误响应

所有错误响应遵循以下格式：

```json
{
  "detail": "错误描述信息"
}
```

常见HTTP状态码：
- `200`: 成功
- `201`: 创建成功
- `204`: 删除成功
- `400`: 请求参数错误
- `401`: 未认证
- `403`: 权限不足
- `404`: 资源不存在
- `500`: 服务器错误
