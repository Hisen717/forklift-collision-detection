# 接口协议定义

## 1. 模块间通信协议

### 1.1 通信方式

| 模块A | 模块B | 通信方式 | 协议 | 说明 |
|-------|-------|---------|------|------|
| 边缘设备 | 视频接入服务 | HTTP/RTSP | REST/RTSP | 视频上传和流推送 |
| 前端 | Web API | HTTP | REST | 业务数据交互 |
| 前端 | WebSocket服务 | WebSocket | Socket.io | 实时推送 |
| Web API | AI服务 | 消息队列 | Celery | 异步任务 |
| AI服务 | 通知服务 | 消息队列 | Redis Pub/Sub | 事件通知 |
| 服务间 | 服务间 | HTTP | REST | 同步调用 |

## 2. 视频接入接口

### 2.1 视频文件上传

**端点**: `POST /api/v1/videos/upload`

**请求**:
```http
POST /api/v1/videos/upload HTTP/1.1
Content-Type: multipart/form-data
Authorization: Bearer <token>

{
  "file": <video_file>,
  "camera_id": 123,
  "forklift_id": 456,
  "recorded_at": "2026-03-03T10:30:00Z",
  "metadata": {
    "location": "仓库A区",
    "driver_id": 789
  }
}
```

**响应**:
```json
{
  "code": 200,
  "message": "上传成功",
  "data": {
    "video_id": 1001,
    "filename": "video_20260303_103000.mp4",
    "status": "processing",
    "upload_url": "https://minio.example.com/videos/1001.mp4"
  }
}
```

### 2.2 实时视频流推送

**端点**: `POST /api/v1/videos/stream/start`

**请求**:
```json
{
  "camera_id": 123,
  "forklift_id": 456,
  "stream_url": "rtsp://camera.local/stream",
  "protocol": "rtsp"
}
```

**响应**:
```json
{
  "code": 200,
  "data": {
    "session_id": "stream_session_001",
    "status": "streaming",
    "hls_url": "https://api.example.com/streams/stream_session_001/index.m3u8"
  }
}
```

### 2.3 视频流停止

**端点**: `POST /api/v1/videos/stream/stop`

**请求**:
```json
{
  "session_id": "stream_session_001"
}
```

## 3. AI分析接口

### 3.1 视频分析任务提交

**内部接口**（通过Celery任务队列）

**任务**: `analyze_video_task`

**参数**:
```python
{
  "video_id": 1001,
  "video_path": "s3://bucket/videos/1001.mp4",
  "analysis_type": "collision_detection",
  "options": {
    "confidence_threshold": 0.7,
    "detect_reasons": true,
    "extract_frames": true
  }
}
```

**返回**:
```python
{
  "task_id": "celery_task_uuid",
  "status": "pending"
}
```

### 3.2 分析结果回调

**内部接口**（通过Redis Pub/Sub）

**频道**: `video_analysis_results`

**消息格式**:
```json
{
  "video_id": 1001,
  "status": "completed",
  "analysis_results": {
    "has_collision": true,
    "collision_count": 2,
    "collisions": [
      {
        "timestamp": 15.5,
        "severity": "medium",
        "confidence": 0.85,
        "reason": "blind_spot",
        "bounding_boxes": [
          {"class": "forklift", "x": 100, "y": 200, "w": 150, "h": 200},
          {"class": "person", "x": 300, "y": 250, "w": 80, "h": 180}
        ]
      }
    ]
  },
  "processing_time": 45.2
}
```

### 3.3 实时帧分析接口

**端点**: `POST /api/v1/ai/analyze-frame`

**请求**:
```json
{
  "frame_data": "<base64_encoded_image>",
  "camera_id": 123,
  "timestamp": "2026-03-03T10:30:15Z"
}
```

**响应**:
```json
{
  "code": 200,
  "data": {
    "detections": [
      {
        "class": "forklift",
        "confidence": 0.92,
        "bbox": [100, 200, 150, 200]
      },
      {
        "class": "person",
        "confidence": 0.88,
        "bbox": [300, 250, 80, 180]
      }
    ],
    "collision_risk": 0.75,
    "warning": "检测到潜在碰撞风险"
  }
}
```

## 4. 碰撞事件接口

### 4.1 获取碰撞列表

**端点**: `GET /api/v1/collisions`

**请求参数**:
```
?page=1
&page_size=20
&severity=medium,high
&start_date=2026-03-01
&end_date=2026-03-31
&driver_id=789
&forklift_id=456
&status=confirmed
```

**响应**:
```json
{
  "code": 200,
  "data": {
    "total": 150,
    "page": 1,
    "page_size": 20,
    "items": [
      {
        "id": 1001,
        "video_id": 2001,
        "forklift_id": 456,
        "driver_id": 789,
        "driver_name": "张三",
        "severity": "medium",
        "reason": "blind_spot",
        "status": "confirmed",
        "collision_time": "2026-03-03T10:30:15Z",
        "location": "仓库A区",
        "confidence_score": 0.85,
        "thumbnail_url": "https://minio.example.com/thumbnails/1001.jpg",
        "video_clip_url": "https://minio.example.com/clips/1001.mp4"
      }
    ]
  }
}
```

### 4.2 获取碰撞详情

**端点**: `GET /api/v1/collisions/{id}`

**响应**:
```json
{
  "code": 200,
  "data": {
    "id": 1001,
    "video_id": 2001,
    "forklift": {
      "id": 456,
      "license_plate": "叉-001",
      "model": "丰田8FD25"
    },
    "driver": {
      "id": 789,
      "name": "张三",
      "employee_id": "EMP001",
      "safety_score": 85
    },
    "severity": "medium",
    "reason": "blind_spot",
    "status": "confirmed",
    "collision_time": "2026-03-03T10:30:15Z",
    "video_timestamp": 15.5,
    "location": "仓库A区",
    "latitude": 31.2304,
    "longitude": 121.4737,
    "confidence_score": 0.85,
    "detection_details": {
      "objects_detected": ["forklift", "person"],
      "collision_point": {"x": 250, "y": 300},
      "impact_speed": 5.2,
      "braking_distance": 2.5
    },
    "description": "叉车在转弯时与行人发生碰撞",
    "injuries": 0,
    "property_damage": 0,
    "reviewed_by": {
      "id": 100,
      "name": "李主管"
    },
    "reviewed_at": "2026-03-03T11:00:00Z",
    "resolution_notes": "已对司机进行安全培训",
    "video_url": "https://minio.example.com/videos/2001.mp4",
    "thumbnail_url": "https://minio.example.com/thumbnails/1001.jpg"
  }
}
```

### 4.3 更新碰撞事件

**端点**: `PUT /api/v1/collisions/{id}`

**请求**:
```json
{
  "status": "resolved",
  "reason": "blind_spot",
  "severity": "medium",
  "description": "叉车在转弯时与行人发生碰撞",
  "resolution_notes": "已对司机进行安全培训，增加盲区警示标识",
  "injuries": 0,
  "property_damage": 0
}
```

## 5. 通知接口

### 5.1 发送通知（内部接口）

**任务**: `send_notification_task`

**参数**:
```python
{
  "notification_type": "collision_alert",
  "channels": ["sms", "wechat", "email"],
  "recipients": [
    {"type": "user", "id": 100},
    {"type": "role", "name": "supervisor"}
  ],
  "data": {
    "collision_id": 1001,
    "severity": "high",
    "driver_name": "张三",
    "location": "仓库A区",
    "time": "2026-03-03T10:30:15Z"
  },
  "template": "collision_alert_template"
}
```

### 5.2 通知模板

**短信模板**:
```
【叉车安全】{severity}级碰撞告警！
司机：{driver_name}
位置：{location}
时间：{time}
请立即查看详情。
```

**企业微信模板**:
```markdown
## 碰撞告警通知

**严重程度**: {severity}
**司机**: {driver_name}
**叉车**: {forklift_plate}
**位置**: {location}
**时间**: {time}

[查看详情]({detail_url})
```

## 6. WebSocket实时推送

### 6.1 连接建立

**端点**: `ws://api.example.com/ws`

**认证**: 通过query参数传递token
```
ws://api.example.com/ws?token=<jwt_token>
```

### 6.2 订阅事件

**客户端发送**:
```json
{
  "action": "subscribe",
  "channels": ["collisions", "system_status", "forklift_online"]
}
```

### 6.3 碰撞事件推送

**服务端推送**:
```json
{
  "event": "collision_detected",
  "channel": "collisions",
  "data": {
    "collision_id": 1001,
    "severity": "high",
    "driver_name": "张三",
    "location": "仓库A区",
    "time": "2026-03-03T10:30:15Z",
    "thumbnail_url": "https://minio.example.com/thumbnails/1001.jpg"
  },
  "timestamp": "2026-03-03T10:30:16Z"
}
```

### 6.4 系统状态推送

**服务端推送**:
```json
{
  "event": "system_status",
  "channel": "system_status",
  "data": {
    "online_forklifts": 25,
    "active_cameras": 48,
    "today_collisions": 12,
    "processing_videos": 3
  },
  "timestamp": "2026-03-03T10:30:00Z"
}
```

## 7. 仪表盘数据接口

### 7.1 主管仪表盘

**端点**: `GET /api/v1/dashboard/supervisor`

**响应**:
```json
{
  "code": 200,
  "data": {
    "summary": {
      "online_forklifts": 25,
      "total_forklifts": 30,
      "active_cameras": 48,
      "today_collisions": 12,
      "this_week_collisions": 45,
      "this_month_collisions": 180
    },
    "recent_collisions": [
      {
        "id": 1001,
        "severity": "high",
        "driver_name": "张三",
        "location": "仓库A区",
        "time": "2026-03-03T10:30:15Z"
      }
    ],
    "collision_trend": [
      {"date": "2026-03-01", "count": 15},
      {"date": "2026-03-02", "count": 18},
      {"date": "2026-03-03", "count": 12}
    ],
    "hotspot_areas": [
      {"location": "仓库A区", "count": 25, "lat": 31.2304, "lng": 121.4737},
      {"location": "仓库B区", "count": 18, "lat": 31.2305, "lng": 121.4738}
    ],
    "top_risk_drivers": [
      {"id": 789, "name": "张三", "collision_count": 5, "safety_score": 65},
      {"id": 790, "name": "李四", "collision_count": 4, "safety_score": 72}
    ]
  }
}
```

### 7.2 司机仪表盘

**端点**: `GET /api/v1/dashboard/driver/{driver_id}`

**响应**:
```json
{
  "code": 200,
  "data": {
    "driver_info": {
      "id": 789,
      "name": "张三",
      "employee_id": "EMP001",
      "safety_score": 85,
      "rank": 15,
      "total_drivers": 50
    },
    "statistics": {
      "total_collisions": 12,
      "this_month_collisions": 2,
      "total_driving_hours": 520,
      "collision_rate": 0.023
    },
    "recent_collisions": [
      {
        "id": 1001,
        "severity": "medium",
        "reason": "blind_spot",
        "time": "2026-03-03T10:30:15Z",
        "location": "仓库A区"
      }
    ],
    "improvement_suggestions": [
      "注意盲区观察，转弯前减速",
      "保持安全车距，避免急刹车",
      "定期检查设备，确保摄像头清晰"
    ],
    "training_materials": [
      {
        "id": 1,
        "title": "盲区安全驾驶培训",
        "type": "video",
        "url": "https://training.example.com/blind-spot.mp4"
      }
    ]
  }
}
```

## 8. 边缘设备接口

### 8.1 设备注册

**端点**: `POST /api/v1/devices/register`

**请求**:
```json
{
  "device_id": "edge_device_001",
  "device_type": "edge_gateway",
  "location": "仓库A区",
  "capabilities": ["video_processing", "local_cache"],
  "hardware_info": {
    "cpu": "ARM Cortex-A72",
    "memory": "4GB",
    "storage": "64GB"
  }
}
```

**响应**:
```json
{
  "code": 200,
  "data": {
    "device_id": "edge_device_001",
    "api_key": "device_api_key_xxx",
    "mqtt_broker": "mqtt://broker.example.com:1883",
    "mqtt_topic": "devices/edge_device_001",
    "config": {
      "upload_interval": 60,
      "video_quality": "high",
      "local_cache_size": "10GB"
    }
  }
}
```

### 8.2 设备心跳

**端点**: `POST /api/v1/devices/heartbeat`

**请求**:
```json
{
  "device_id": "edge_device_001",
  "status": "online",
  "metrics": {
    "cpu_usage": 45.2,
    "memory_usage": 68.5,
    "disk_usage": 32.1,
    "network_latency": 25
  },
  "connected_cameras": [123, 124, 125]
}
```

## 9. 错误码定义

| 错误码 | 说明 | HTTP状态码 |
|--------|------|-----------|
| 200 | 成功 | 200 |
| 400 | 请求参数错误 | 400 |
| 401 | 未授权 | 401 |
| 403 | 无权限 | 403 |
| 404 | 资源不存在 | 404 |
| 409 | 资源冲突 | 409 |
| 422 | 数据验证失败 | 422 |
| 429 | 请求过于频繁 | 429 |
| 500 | 服务器内部错误 | 500 |
| 503 | 服务不可用 | 503 |

## 10. API版本管理

- 当前版本：v1
- 版本路径：`/api/v1/`
- 版本策略：向后兼容，重大变更发布新版本
- 废弃策略：旧版本至少保留6个月
