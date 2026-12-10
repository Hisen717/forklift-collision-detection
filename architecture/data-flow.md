# 数据流与消息队列架构

## 1. 数据流概览

### 1.1 整体数据流图

```
┌─────────────┐
│ 边缘设备     │
│ (摄像头)     │
└──────┬──────┘
       │ 视频流/文件
       ▼
┌─────────────────────────────────────────────────────────┐
│                    视频接入层                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │ RTSP接收 │  │ HTTP上传 │  │ MQTT接收 │              │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘              │
│       └─────────────┴─────────────┘                     │
│                     │                                    │
│              ┌──────▼──────┐                            │
│              │ 视频预处理   │                            │
│              │ - 格式转换   │                            │
│              │ - 关键帧提取 │                            │
│              └──────┬──────┘                            │
└─────────────────────┼──────────────────────────────────┘
                      │
                      ▼
              ┌───────────────┐
              │ MinIO存储     │
              │ (原始视频)    │
              └───────┬───────┘
                      │
                      │ 触发分析任务
                      ▼
┌─────────────────────────────────────────────────────────┐
│                  消息队列层 (Celery + Redis)              │
│                                                          │
│  ┌──────────────────────────────────────────────────┐  │
│  │  任务队列                                         │  │
│  │  - video_analysis_queue (高优先级)               │  │
│  │  - notification_queue (中优先级)                 │  │
│  │  - report_generation_queue (低优先级)            │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│                    AI分析层                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐             │
│  │ 目标检测  │→│ 目标跟踪  │→│ 碰撞判定  │             │
│  │ (YOLOv8) │  │(DeepSORT)│  │          │             │
│  └──────────┘  └──────────┘  └────┬─────┘             │
│                                    │                    │
│                              ┌─────▼─────┐             │
│                              │ 原因分类   │             │
│                              └─────┬─────┘             │
└────────────────────────────────────┼─────────────────────┘
                                     │
                      ┌──────────────┴──────────────┐
                      │                             │
                      ▼                             ▼
              ┌───────────────┐           ┌─────────────────┐
              │ PostgreSQL    │           │ Redis Pub/Sub   │
              │ (碰撞事件)    │           │ (实时事件)      │
              └───────┬───────┘           └────────┬────────┘
                      │                            │
                      │                            │
                      ▼                            ▼
┌─────────────────────────────────────────────────────────┐
│                    通知分发层                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐             │
│  │ 短信通知  │  │ 企业微信  │  │ 邮件通知  │             │
│  └──────────┘  └──────────┘  └──────────┘             │
│  ┌──────────┐  ┌──────────┐                           │
│  │ WebSocket │  │ Web推送   │                           │
│  └──────────┘  └──────────┘                           │
└─────────────────────────────────────────────────────────┘
                      │
                      ▼
              ┌───────────────┐
              │ 前端应用       │
              │ (实时更新)     │
              └───────────────┘
```

## 2. 核心数据流详解

### 2.1 视频上传与处理流程

```
1. 边缘设备上传视频
   ↓
2. API接收并验证
   ↓
3. 保存到MinIO
   ↓
4. 创建Video记录（status=uploading）
   ↓
5. 提取视频元数据（分辨率、时长、帧率）
   ↓
6. 更新Video记录（status=processing）
   ↓
7. 发送Celery任务到video_analysis_queue
   ↓
8. AI Worker接收任务
   ↓
9. 下载视频并分析
   ↓
10. 检测到碰撞 → 创建Collision记录
   ↓
11. 发布事件到Redis Pub/Sub
   ↓
12. 通知服务订阅事件 → 发送告警
   ↓
13. WebSocket推送到前端
   ↓
14. 更新Video记录（status=completed）
```

### 2.2 实时视频流处理流程

```
1. 边缘设备推送RTSP流
   ↓
2. FFmpeg接收并转码
   ↓
3. 生成HLS切片
   ↓
4. 每N秒提取关键帧
   ↓
5. 关键帧送入AI分析
   ↓
6. 实时检测碰撞风险
   ↓
7. 风险超过阈值 → 触发告警
   ↓
8. 保存视频片段到MinIO
   ↓
9. 创建Collision记录
   ↓
10. 实时推送到前端
```

### 2.3 碰撞事件处理流程

```
1. AI检测到碰撞
   ↓
2. 创建Collision记录（status=detected）
   ↓
3. 发布collision_detected事件
   ↓
4. 通知服务接收事件
   ↓
5. 根据严重程度选择通知渠道
   - HIGH/CRITICAL → 短信 + 企业微信 + WebSocket
   - MEDIUM → 企业微信 + WebSocket
   - LOW → WebSocket
   ↓
6. 发送通知任务到notification_queue
   ↓
7. 通知Worker执行发送
   ↓
8. 记录通知结果到Notification表
   ↓
9. WebSocket推送到前端
   ↓
10. 主管审核 → 更新status=confirmed
```

## 3. 消息队列架构

### 3.1 Celery任务队列设计

**队列配置**:
```python
CELERY_TASK_ROUTES = {
    # 视频分析队列（高优先级）
    'app.services.video_processor.analyze_video_task': {
        'queue': 'video_analysis',
        'routing_key': 'video.analysis',
        'priority': 9
    },

    # 实时帧分析队列（最高优先级）
    'app.services.collision_detector.analyze_frame_task': {
        'queue': 'realtime_analysis',
        'routing_key': 'realtime.analysis',
        'priority': 10
    },

    # 通知队列（中优先级）
    'app.services.notification_service.send_notification_task': {
        'queue': 'notifications',
        'routing_key': 'notification.send',
        'priority': 7
    },

    # 报表生成队列（低优先级）
    'app.services.report_service.generate_report_task': {
        'queue': 'reports',
        'routing_key': 'report.generate',
        'priority': 3
    },

    # 数据清理队列（最低优先级）
    'app.services.maintenance.cleanup_old_data_task': {
        'queue': 'maintenance',
        'routing_key': 'maintenance.cleanup',
        'priority': 1
    }
}
```

**Worker配置**:
```bash
# 视频分析Worker（GPU加速）
celery -A app.services.celery_app worker \
  -Q video_analysis,realtime_analysis \
  -c 2 \
  --max-tasks-per-child=10 \
  -n video_worker@%h

# 通知Worker（高并发）
celery -A app.services.celery_app worker \
  -Q notifications \
  -c 10 \
  --max-tasks-per-child=100 \
  -n notification_worker@%h

# 报表Worker（CPU密集）
celery -A app.services.celery_app worker \
  -Q reports,maintenance \
  -c 4 \
  --max-tasks-per-child=50 \
  -n report_worker@%h
```

### 3.2 Redis Pub/Sub事件总线

**事件频道**:
```python
REDIS_CHANNELS = {
    'collision_detected': 'events:collision:detected',
    'collision_confirmed': 'events:collision:confirmed',
    'video_processed': 'events:video:processed',
    'system_alert': 'events:system:alert',
    'forklift_online': 'events:forklift:online',
    'forklift_offline': 'events:forklift:offline'
}
```

**事件发布**:
```python
# 发布碰撞检测事件
redis_client.publish(
    'events:collision:detected',
    json.dumps({
        'collision_id': 1001,
        'severity': 'high',
        'driver_id': 789,
        'timestamp': '2026-03-03T10:30:15Z'
    })
)
```

**事件订阅**:
```python
# 通知服务订阅碰撞事件
pubsub = redis_client.pubsub()
pubsub.subscribe('events:collision:detected')

for message in pubsub.listen():
    if message['type'] == 'message':
        event_data = json.loads(message['data'])
        send_notification_task.delay(event_data)
```

## 4. 数据存储策略

### 4.1 数据分层存储

**热数据（Redis）**:
- 用户会话（TTL: 30分钟）
- 实时统计数据（TTL: 5分钟）
- 在线设备状态（TTL: 1分钟）
- 视频处理任务状态（TTL: 24小时）

**温数据（PostgreSQL）**:
- 最近30天的碰撞事件
- 活跃用户数据
- 当前叉车和摄像头信息

**冷数据（PostgreSQL归档表）**:
- 30天以前的碰撞事件
- 历史视频记录
- 审计日志

**对象存储（MinIO）**:
- 原始视频文件（保留90天）
- 碰撞视频片段（保留1年）
- 缩略图（保留1年）
- 报表文件（保留3年）

### 4.2 数据生命周期管理

```python
# 数据清理策略
DATA_RETENTION_POLICY = {
    'videos': {
        'raw_videos': 90,  # 原始视频保留90天
        'collision_clips': 365,  # 碰撞片段保留1年
        'thumbnails': 365
    },
    'collisions': {
        'active_records': 30,  # 活跃记录保留30天
        'archived_records': 1095  # 归档记录保留3年
    },
    'logs': {
        'application_logs': 30,
        'access_logs': 90,
        'audit_logs': 1095
    }
}
```

## 5. 实时数据流

### 5.1 WebSocket推送架构

**连接管理**:
```python
# 连接池管理
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, user_id: str):
        await websocket.accept()
        if user_id not in self.active_connections:
            self.active_connections[user_id] = []
        self.active_connections[user_id].append(websocket)

    async def broadcast_to_role(self, role: str, message: dict):
        # 向特定角色的所有用户广播
        users = get_users_by_role(role)
        for user_id in users:
            await self.send_to_user(user_id, message)
```

**推送策略**:
- 碰撞事件：立即推送给主管和相关司机
- 系统状态：每5秒推送一次
- 在线状态：设备上下线时推送
- 视频处理进度：每10%进度推送一次

### 5.2 数据聚合与缓存

**实时统计缓存**:
```python
# Redis缓存键设计
CACHE_KEYS = {
    'dashboard:supervisor:summary': 'cache:dashboard:supervisor:summary',
    'dashboard:driver:{driver_id}': 'cache:dashboard:driver:{driver_id}',
    'statistics:today:collisions': 'cache:stats:today:collisions',
    'statistics:online:forklifts': 'cache:stats:online:forklifts'
}

# 缓存更新策略
- 主管仪表盘：每5秒更新
- 司机仪表盘：每30秒更新
- 统计数据：每分钟更新
```

## 6. 数据一致性保证

### 6.1 事务处理

**强一致性场景**:
```python
# 碰撞事件创建（使用数据库事务）
async def create_collision_event(video_id, detection_result):
    async with db.transaction():
        # 1. 创建碰撞记录
        collision = await Collision.create(**detection_result)

        # 2. 更新视频记录
        await Video.filter(id=video_id).update(
            has_collision=True,
            collision_count=F('collision_count') + 1
        )

        # 3. 更新司机统计
        await Driver.filter(id=collision.driver_id).update(
            total_collisions=F('total_collisions') + 1
        )

        return collision
```

**最终一致性场景**:
```python
# 视频分析结果（异步更新）
async def process_video_analysis_result(result):
    # 1. 立即保存碰撞事件
    collision = await save_collision(result)

    # 2. 异步发送通知（可能延迟）
    send_notification_task.delay(collision.id)

    # 3. 异步更新统计（可能延迟）
    update_statistics_task.delay(collision.driver_id)
```

### 6.2 分布式锁

**防止重复处理**:
```python
# 使用Redis分布式锁
async def analyze_video_with_lock(video_id):
    lock_key = f'lock:video:analysis:{video_id}'
    lock = redis_client.lock(lock_key, timeout=300)

    if lock.acquire(blocking=False):
        try:
            # 执行视频分析
            result = await analyze_video(video_id)
            return result
        finally:
            lock.release()
    else:
        raise Exception('视频正在处理中')
```

## 7. 性能优化

### 7.1 批量处理

**批量插入**:
```python
# 批量保存检测结果
async def save_detections_batch(detections: List[dict]):
    # 每100条批量插入
    batch_size = 100
    for i in range(0, len(detections), batch_size):
        batch = detections[i:i+batch_size]
        await Detection.bulk_create([
            Detection(**d) for d in batch
        ])
```

**批量通知**:
```python
# 合并相同类型的通知
async def send_notifications_batch(notifications: List[dict]):
    # 按渠道分组
    grouped = group_by_channel(notifications)

    # 批量发送
    for channel, items in grouped.items():
        if channel == 'sms':
            await send_sms_batch(items)
        elif channel == 'wechat':
            await send_wechat_batch(items)
```

### 7.2 数据预聚合

**定时聚合任务**:
```python
# 每小时聚合统计数据
@celery_app.task
def aggregate_hourly_statistics():
    # 聚合碰撞统计
    hourly_stats = db.query(
        func.date_trunc('hour', Collision.collision_time).label('hour'),
        func.count(Collision.id).label('count'),
        func.avg(Collision.severity).label('avg_severity')
    ).group_by('hour').all()

    # 保存到聚合表
    HourlyStatistics.bulk_create(hourly_stats)
```

## 8. 监控与追踪

### 8.1 数据流监控指标

- **视频处理延迟**：从上传到分析完成的时间
- **队列积压**：各队列中待处理任务数
- **通知送达率**：通知成功发送的比例
- **WebSocket连接数**：当前活跃连接数
- **缓存命中率**：Redis缓存命中率

### 8.2 链路追踪

```python
# 使用correlation_id追踪整个数据流
async def upload_video(file, correlation_id=None):
    if not correlation_id:
        correlation_id = str(uuid.uuid4())

    logger.info(f'[{correlation_id}] 开始上传视频')

    # 保存视频
    video = await save_video(file)
    logger.info(f'[{correlation_id}] 视频保存完成: {video.id}')

    # 提交分析任务
    task = analyze_video_task.apply_async(
        args=[video.id],
        headers={'correlation_id': correlation_id}
    )
    logger.info(f'[{correlation_id}] 分析任务提交: {task.id}')

    return video
```

## 9. 容错与恢复

### 9.1 任务重试策略

```python
@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=60
)
def analyze_video_task(self, video_id):
    try:
        result = analyze_video(video_id)
        return result
    except Exception as exc:
        # 指数退避重试
        retry_delay = 60 * (2 ** self.request.retries)
        raise self.retry(exc=exc, countdown=retry_delay)
```

### 9.2 死信队列

```python
# 失败任务进入死信队列
CELERY_TASK_REJECT_ON_WORKER_LOST = True
CELERY_TASK_ACKS_LATE = True

# 死信队列处理
@celery_app.task
def handle_failed_task(task_id, task_name, args, kwargs, exc):
    # 记录失败任务
    FailedTask.create(
        task_id=task_id,
        task_name=task_name,
        args=args,
        kwargs=kwargs,
        error=str(exc)
    )

    # 发送告警
    send_alert('任务执行失败', task_name)
```
