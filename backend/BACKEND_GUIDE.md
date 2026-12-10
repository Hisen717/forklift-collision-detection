# 后端API开发指南

## 已完成功能

### 1. 视频上传和流式传输API

#### 分片上传（大文件）
```bash
# 1. 初始化上传
POST /api/v1/videos/upload/initiate
Content-Type: multipart/form-data

filename: video.mp4
file_size: 104857600
camera_id: 1

# 2. 上传分片
POST /api/v1/videos/upload/chunk
Content-Type: multipart/form-data

video_id: 1
upload_id: xxx
chunk_index: 0
chunk: <binary data>

# 3. 完成上传
POST /api/v1/videos/upload/complete
Content-Type: multipart/form-data

video_id: 1
upload_id: xxx
parts: [{"part_number": 1, "etag": "xxx"}]
```

#### 小文件直接上传
```bash
POST /api/v1/videos/upload
Content-Type: multipart/form-data

file: <video file>
camera_id: 1
```

#### 视频流式传输
```bash
# 流式播放
GET /api/v1/videos/{video_id}/stream

# 下载（预签名URL）
GET /api/v1/videos/{video_id}/download
```

### 2. WebSocket实时推送服务

#### 连接WebSocket
```javascript
const ws = new WebSocket('ws://localhost:8000/api/v1/ws?token=<jwt_token>');

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log('收到消息:', data);
};

// 订阅碰撞事件
ws.send(JSON.stringify({
  type: 'subscribe',
  topic: 'collisions'
}));

// 心跳检测
ws.send(JSON.stringify({ type: 'ping' }));
```

#### 消息类型
- `connection`: 连接成功
- `collision`: 碰撞事件通知
- `video_processed`: 视频处理完成
- `system_alert`: 系统告警

### 3. MinIO视频存储服务

位置: `backend/app/services/storage_service.py`

功能:
- 文件上传（支持分片）
- 文件下载和流式传输
- 预签名URL生成
- 文件删除和管理

### 4. Redis缓存服务

位置: `backend/app/services/cache_service.py`

功能:
- 视频信息缓存
- 碰撞统计缓存
- 仪表盘数据缓存
- API速率限制

### 5. 数据库优化

#### TimescaleDB集成
- 碰撞事件时序数据存储
- 连续聚合视图（每小时统计）
- 自动数据压缩和保留策略

#### 连接池优化
```python
# database.py
pool_size=20          # 连接池大小
max_overflow=40       # 最大溢出连接
pool_recycle=3600     # 连接回收时间
pool_timeout=30       # 获取连接超时
```

#### 性能索引
- 视频表: status, camera_id, uploaded_at
- 碰撞表: video_id, camera_id, severity_score, detected_at
- 用户表: email, username

### 6. API限流中间件

位置: `backend/app/core/middleware.py`

#### 全局限流
- 100次请求/分钟（每IP或用户）

#### 上传限流
- 10次上传/小时（每用户）

### 7. 数据库迁移（Alembic）

```bash
# 初始化数据库
cd backend
alembic upgrade head

# 创建新迁移
alembic revision --autogenerate -m "描述"

# 回滚
alembic downgrade -1
```

## 环境配置

### 1. 安装依赖
```bash
cd backend
pip install -r requirements.txt
```

### 2. 配置环境变量
复制 `.env.example` 到 `.env` 并修改:

```env
# 数据库
DATABASE_URL=postgresql://user:pass@localhost:5432/forklift_db

# Redis
REDIS_URL=redis://localhost:6379/0

# MinIO
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin123
MINIO_BUCKET_NAME=forklift-videos

# JWT
SECRET_KEY=your-secret-key-change-in-production
```

### 3. 启动服务

#### 启动依赖服务（Docker）
```bash
docker-compose up -d postgres redis minio
```

#### 运行数据库迁移
```bash
cd backend
alembic upgrade head
```

#### 启动API服务
```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API文档

启动服务后访问:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 健康检查

```bash
curl http://localhost:8000/health
```

返回:
```json
{
  "status": "healthy",
  "redis": "connected",
  "database": {
    "status": "connected",
    "pool_stats": {
      "pool_size": 20,
      "checked_in": 18,
      "checked_out": 2,
      "overflow": 0,
      "total_connections": 20
    }
  }
}
```

## 性能优化建议

### 1. 数据库
- 使用连接池复用连接
- 启用查询缓存
- 定期清理旧数据
- 使用TimescaleDB压缩策略

### 2. 缓存
- 视频信息缓存1小时
- 统计数据缓存5分钟
- 仪表盘数据缓存1分钟

### 3. 文件存储
- 大文件使用分片上传
- 启用CDN加速
- 设置合理的过期策略

### 4. API限流
- 根据业务调整限流阈值
- 区分不同用户等级的限流策略
- 监控限流触发情况

## 下一步工作

1. 实现Celery异步任务处理
2. 添加视频处理任务队列
3. 完善错误处理和日志记录
4. 添加API性能监控
5. 实现数据备份策略
