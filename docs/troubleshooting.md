# 故障排查指南

## 概述

本指南帮助您快速诊断和解决叉车碰撞检测系统的常见问题。按照问题分类查找对应的解决方案。

## 快速诊断

### 系统健康检查

运行以下命令检查系统整体状态：

```bash
# 检查所有服务状态
docker-compose ps

# 查看服务日志
docker-compose logs --tail=100

# 检查系统资源使用
docker stats
```

### 常见问题快速索引

| 问题类型 | 跳转章节 |
|---------|---------|
| 无法登录 | [认证问题](#认证问题) |
| 视频无法播放 | [视频问题](#视频问题) |
| 碰撞检测不准 | [AI检测问题](#ai检测问题) |
| 通知未收到 | [通知问题](#通知问题) |
| 页面加载慢 | [性能问题](#性能问题) |
| 数据库错误 | [数据库问题](#数据库问题) |
| 摄像头离线 | [硬件问题](#硬件问题) |

## 认证问题

### 问题1：无法登录系统

**症状**：输入用户名密码后提示"用户名或密码错误"

**可能原因**：
1. 用户名或密码输入错误
2. 账号被禁用
3. 数据库连接失败
4. JWT密钥配置错误

**解决步骤**：

1. 确认用户名密码正确
```bash
# 重置用户密码
docker-compose exec backend python scripts/reset_password.py --username <用户名>
```

2. 检查用户状态
```bash
# 进入数据库
docker-compose exec postgres psql -U forklift_user -d forklift_db

# 查询用户状态
SELECT id, username, is_active FROM users WHERE username = '<用户名>';

# 激活用户
UPDATE users SET is_active = true WHERE username = '<用户名>';
```

3. 检查后端日志
```bash
docker-compose logs backend | grep -i "auth\|login"
```

4. 验证JWT配置
```bash
# 检查环境变量
docker-compose exec backend env | grep SECRET_KEY
```

### 问题2：Token过期频繁

**症状**：频繁提示需要重新登录

**可能原因**：
1. Token过期时间设置过短
2. 系统时间不同步
3. Redis缓存问题

**解决步骤**：

1. 调整Token过期时间
```python
# backend/app/core/config.py
ACCESS_TOKEN_EXPIRE_MINUTES = 60  # 增加到60分钟
REFRESH_TOKEN_EXPIRE_DAYS = 7     # 刷新令牌7天
```

2. 检查系统时间
```bash
# 检查容器时间
docker-compose exec backend date
docker-compose exec postgres date

# 同步时间
sudo ntpdate -u time.nist.gov
```

3. 检查Redis状态
```bash
docker-compose exec redis redis-cli ping
# 应返回 PONG
```

## 视频问题

### 问题3：视频上传失败

**症状**：上传视频时提示"上传失败"或超时

**可能原因**：
1. 文件过大
2. MinIO存储空间不足
3. 网络超时
4. 文件格式不支持

**解决步骤**：

1. 检查文件大小和格式
```bash
# 支持的格式：mp4, avi, mov, mkv
# 最大文件大小：500MB（可配置）
```

2. 检查MinIO状态
```bash
# 检查MinIO服务
docker-compose ps minio

# 检查存储空间
docker-compose exec minio df -h

# 查看MinIO日志
docker-compose logs minio --tail=50
```

3. 测试MinIO连接
```bash
# 使用mc客户端测试
mc alias set local http://localhost:9000 minioadmin minioadmin
mc ls local/forklift-videos
```

4. 增加上传超时时间
```python
# backend/app/core/config.py
UPLOAD_TIMEOUT = 300  # 增加到300秒
```

### 问题4：视频无法播放

**症状**：点击视频播放按钮无反应或黑屏

**可能原因**：
1. 视频文件损坏
2. 视频编码不支持
3. MinIO访问权限问题
4. 浏览器不支持

**解决步骤**：

1. 检查视频文件
```bash
# 进入MinIO容器
docker-compose exec minio sh

# 检查文件是否存在
ls -lh /data/forklift-videos/

# 使用ffprobe检查视频信息
ffprobe /data/forklift-videos/<video_file>
```

2. 检查MinIO访问策略
```bash
# 设置bucket为public-read
mc policy set download local/forklift-videos
```

3. 转换视频编码
```bash
# 使用ffmpeg转换为H.264编码
ffmpeg -i input.mp4 -c:v libx264 -c:a aac output.mp4
```

4. 检查浏览器控制台错误
```
F12 -> Console -> 查看错误信息
```

### 问题5：视频处理队列堵塞

**症状**：上传的视频长时间处于"处理中"状态

**可能原因**：
1. Celery worker未运行
2. GPU资源不足
3. 视频文件过大
4. AI模型加载失败

**解决步骤**：

1. 检查Celery worker状态
```bash
# 查看worker状态
docker-compose exec backend celery -A app.services.celery_app inspect active

# 查看队列长度
docker-compose exec backend celery -A app.services.celery_app inspect stats
```

2. 重启Celery worker
```bash
docker-compose restart celery-worker
```

3. 检查GPU使用情况
```bash
# 如果使用GPU
nvidia-smi

# 查看GPU容器
docker-compose logs celery-worker | grep -i gpu
```

4. 清理失败任务
```bash
# 进入Redis清理队列
docker-compose exec redis redis-cli
> KEYS celery*
> DEL celery-task-meta-<task_id>
```

## AI检测问题

### 问题6：碰撞检测不准确

**症状**：漏检或误检碰撞事件

**可能原因**：
1. 摄像头角度不佳
2. 光线条件差
3. AI模型参数需要调整
4. 模型版本过旧

**解决步骤**：

1. 检查摄像头画面质量
```bash
# 查看实时画面
# 确保：
# - 覆盖关键区域
# - 光线充足
# - 画面清晰
# - 无遮挡
```

2. 调整检测参数
```python
# backend/app/services/ai/detector.py
CONFIDENCE_THRESHOLD = 0.5  # 降低阈值增加检测灵敏度
IOU_THRESHOLD = 0.4         # 调整重叠度阈值
```

3. 更新AI模型
```bash
# 下载最新模型
cd backend/ai/models/
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt

# 更新配置
# backend/app/core/config.py
MODEL_PATH = "ai/models/yolov8m.pt"
```

4. 重新训练模型（如有标注数据）
```bash
# 使用自定义数据集训练
python scripts/train_model.py --data custom_dataset.yaml --epochs 100
```

### 问题7：AI服务响应慢

**症状**：视频分析耗时过长

**可能原因**：
1. CPU/GPU资源不足
2. 批处理大小不合适
3. 模型过大
4. 并发处理过多

**解决步骤**：

1. 检查资源使用
```bash
# CPU和内存
docker stats

# GPU（如果使用）
nvidia-smi
```

2. 优化批处理配置
```python
# backend/app/services/ai/detector.py
BATCH_SIZE = 4  # 根据GPU内存调整
```

3. 使用更轻量的模型
```python
# 从yolov8m改为yolov8n（更快但精度略低）
MODEL_PATH = "ai/models/yolov8n.pt"
```

4. 增加worker数量
```yaml
# docker-compose.yml
celery-worker:
  deploy:
    replicas: 3  # 增加worker实例
```

## 通知问题

### 问题8：未收到通知

**症状**：碰撞发生但未收到邮件或短信通知

**可能原因**：
1. 通知服务未配置
2. 邮件/短信服务异常
3. 用户通知设置关闭
4. 通知队列堵塞

**解决步骤**：

1. 检查通知配置
```bash
# 检查环境变量
docker-compose exec backend env | grep -E "SMTP|SMS"

# 应包含：
# SMTP_HOST=smtp.gmail.com
# SMTP_PORT=587
# SMTP_USER=maintainer@example.com
# SMTP_PASSWORD=your-password
```

2. 测试邮件发送
```bash
# 进入后端容器
docker-compose exec backend python

# 测试发送邮件
from app.services.notification import send_email
send_email("test@example.com", "Test", "This is a test")
```

3. 检查用户通知设置
```sql
-- 查询用户通知设置
SELECT * FROM user_notification_settings WHERE user_id = <user_id>;

-- 启用所有通知
UPDATE user_notification_settings
SET email_enabled = true, sms_enabled = true
WHERE user_id = <user_id>;
```

4. 检查通知队列
```bash
# 查看Celery任务
docker-compose exec backend celery -A app.services.celery_app inspect active

# 查看失败任务
docker-compose logs celery-worker | grep -i "error\|failed"
```

### 问题9：通知延迟

**症状**：通知延迟几分钟才收到

**可能原因**：
1. 队列处理慢
2. 邮件服务器响应慢
3. Worker数量不足

**解决步骤**：

1. 增加Celery worker
```yaml
# docker-compose.yml
celery-worker:
  deploy:
    replicas: 3
```

2. 调整任务优先级
```python
# backend/app/services/notification.py
# 高优先级通知
send_notification.apply_async(args=[...], priority=9)
```

3. 使用异步邮件服务
```python
# 使用SendGrid或AWS SES等服务
# 比SMTP更快更可靠
```

## 性能问题

### 问题10：页面加载慢

**症状**：打开页面需要等待很久

**可能原因**：
1. 数据库查询慢
2. 前端资源未优化
3. 网络带宽不足
4. 服务器资源不足

**解决步骤**：

1. 检查数据库查询性能
```sql
-- 启用慢查询日志
ALTER SYSTEM SET log_min_duration_statement = 1000;

-- 查看慢查询
SELECT * FROM pg_stat_statements
ORDER BY mean_exec_time DESC
LIMIT 10;
```

2. 添加数据库索引
```sql
-- 常用查询添加索引
CREATE INDEX idx_collisions_time ON collisions(collision_time);
CREATE INDEX idx_collisions_driver ON collisions(driver_id);
CREATE INDEX idx_videos_camera ON videos(camera_id);
```

3. 启用前端缓存
```javascript
// frontend/next.config.js
module.exports = {
  compress: true,
  generateEtags: true,
}
```

4. 使用CDN加速静态资源
```bash
# 将静态资源上传到CDN
# 修改前端配置使用CDN地址
```

### 问题11：数据库连接池耗尽

**症状**：提示"too many connections"

**可能原因**：
1. 连接未正确释放
2. 连接池配置过小
3. 并发请求过多

**解决步骤**：

1. 检查当前连接数
```sql
SELECT count(*) FROM pg_stat_activity;
SELECT max_connections FROM pg_settings WHERE name = 'max_connections';
```

2. 增加连接池大小
```python
# backend/app/core/database.py
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=30,        # 增加连接池大小
    max_overflow=60,     # 增加溢出连接数
    pool_pre_ping=True,
    pool_recycle=3600,   # 1小时回收连接
)
```

3. 增加数据库最大连接数
```sql
-- 修改PostgreSQL配置
ALTER SYSTEM SET max_connections = 200;
-- 重启数据库
```

4. 检查连接泄漏
```bash
# 查看长时间运行的查询
docker-compose exec postgres psql -U forklift_user -d forklift_db -c "
SELECT pid, now() - pg_stat_activity.query_start AS duration, query
FROM pg_stat_activity
WHERE state = 'active'
ORDER BY duration DESC;
"
```

## 数据库问题

### 问题12：数据库启动失败

**症状**：docker-compose up时数据库容器无法启动

**可能原因**：
1. 数据目录权限问题
2. 端口被占用
3. 数据文件损坏
4. 磁盘空间不足

**解决步骤**：

1. 检查日志
```bash
docker-compose logs postgres
```

2. 检查端口占用
```bash
# Windows
netstat -ano | findstr :5432

# Linux/Mac
lsof -i :5432
```

3. 检查磁盘空间
```bash
df -h
```

4. 重置数据库（注意：会丢失数据）
```bash
# 停止服务
docker-compose down

# 删除数据卷
docker volume rm forklift-collision-detection_postgres_data

# 重新启动
docker-compose up -d postgres
```

### 问题13：数据库迁移失败

**症状**：运行alembic upgrade head失败

**可能原因**：
1. 迁移脚本错误
2. 数据库状态不一致
3. 权限不足

**解决步骤**：

1. 检查当前迁移版本
```bash
docker-compose exec backend alembic current
```

2. 查看迁移历史
```bash
docker-compose exec backend alembic history
```

3. 回滚到上一个版本
```bash
docker-compose exec backend alembic downgrade -1
```

4. 手动修复数据库
```sql
-- 查看alembic版本表
SELECT * FROM alembic_version;

-- 如果需要，手动更新版本
UPDATE alembic_version SET version_num = '<target_version>';
```

5. 重新运行迁移
```bash
docker-compose exec backend alembic upgrade head
```

## 硬件问题

### 问题14：摄像头离线

**症状**：系统显示摄像头离线

**可能原因**：
1. 网络连接断开
2. 摄像头电源问题
3. IP地址变更
4. 摄像头固件问题

**解决步骤**：

1. 检查网络连接
```bash
# Ping摄像头IP
ping <camera_ip>

# 检查RTSP流
ffplay rtsp://<camera_ip>/stream
```

2. 检查摄像头配置
```sql
-- 查看摄像头配置
SELECT * FROM cameras WHERE id = <camera_id>;

-- 更新摄像头IP
UPDATE cameras SET rtsp_url = 'rtsp://new_ip/stream' WHERE id = <camera_id>;
```

3. 重启摄像头
```bash
# 通过摄像头管理界面重启
# 或断电重启
```

4. 检查视频流服务
```bash
# 查看视频流处理日志
docker-compose logs video-processor | grep -i camera
```

### 问题15：GPU不可用

**症状**：AI检测使用CPU运行，速度很慢

**可能原因**：
1. NVIDIA驱动未安装
2. nvidia-docker未配置
3. GPU被其他进程占用

**解决步骤**：

1. 检查GPU状态
```bash
nvidia-smi
```

2. 检查Docker GPU支持
```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

3. 配置docker-compose使用GPU
```yaml
# docker-compose.yml
services:
  backend:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

4. 重启服务
```bash
docker-compose down
docker-compose up -d
```

## 日志分析

### 查看各服务日志

```bash
# 后端日志
docker-compose logs backend --tail=100 -f

# 前端日志
docker-compose logs frontend --tail=100 -f

# 数据库日志
docker-compose logs postgres --tail=100 -f

# Celery日志
docker-compose logs celery-worker --tail=100 -f

# Redis日志
docker-compose logs redis --tail=100 -f

# MinIO日志
docker-compose logs minio --tail=100 -f
```

### 日志级别调整

```python
# backend/app/core/config.py
LOG_LEVEL = "DEBUG"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
```

### 日志聚合

使用ELK Stack收集和分析日志：

```bash
# 启动ELK
docker-compose -f docker-compose.elk.yml up -d

# 访问Kibana
http://localhost:5601
```

## 监控和告警

### Prometheus监控

```bash
# 访问Prometheus
http://localhost:9090

# 常用查询
# CPU使用率
rate(process_cpu_seconds_total[5m])

# 内存使用
process_resident_memory_bytes

# 请求延迟
http_request_duration_seconds
```

### Grafana仪表盘

```bash
# 访问Grafana
http://localhost:3001

# 默认账号密码
admin / admin
```

### 健康检查

```bash
# 后端健康检查
curl http://localhost:8000/health

# 数据库健康检查
docker-compose exec postgres pg_isready

# Redis健康检查
docker-compose exec redis redis-cli ping
```

## 备份和恢复

### 数据库备份

```bash
# 完整备份
docker-compose exec postgres pg_dump -U forklift_user forklift_db > backup_$(date +%Y%m%d).sql

# 仅备份数据
docker-compose exec postgres pg_dump -U forklift_user -a forklift_db > data_backup.sql

# 仅备份结构
docker-compose exec postgres pg_dump -U forklift_user -s forklift_db > schema_backup.sql
```

### 数据库恢复

```bash
# 恢复数据库
docker-compose exec -T postgres psql -U forklift_user forklift_db < backup.sql

# 恢复到新数据库
docker-compose exec postgres createdb -U forklift_user forklift_db_restore
docker-compose exec -T postgres psql -U forklift_user forklift_db_restore < backup.sql
```

### 视频备份

```bash
# 使用MinIO客户端备份
mc mirror minio/forklift-videos /backup/videos/$(date +%Y%m%d)

# 使用rsync备份
rsync -avz /path/to/minio/data/ /backup/minio/
```

## 紧急恢复流程

### 系统完全崩溃

1. 停止所有服务
```bash
docker-compose down
```

2. 备份当前数据（如果可能）
```bash
cp -r ./data ./data_backup_$(date +%Y%m%d)
```

3. 从最近的备份恢复
```bash
# 恢复数据库
docker-compose up -d postgres
docker-compose exec -T postgres psql -U forklift_user forklift_db < latest_backup.sql

# 恢复视频文件
rsync -avz /backup/videos/ ./data/minio/
```

4. 重启所有服务
```bash
docker-compose up -d
```

5. 验证系统功能
```bash
# 检查服务状态
docker-compose ps

# 测试登录
curl -X POST http://localhost:8000/api/v1/auth/login \
  -d "username=admin&password=admin123"

# 测试视频列表
curl -H "Authorization: Bearer <token>" \
  http://localhost:8000/api/v1/videos
```

## 联系技术支持

如果以上方法都无法解决问题，请联系技术支持：

**技术支持热线**：400-XXX-XXXX（工作日 9:00-18:00）
**紧急支持**：138-XXXX-XXXX（24小时）
**邮箱**：support@example.com

**提供以下信息以便快速诊断**：
1. 问题描述和复现步骤
2. 错误信息和截图
3. 系统日志（最近100行）
4. 系统版本信息
5. 服务器配置信息

```bash
# 收集诊断信息
./scripts/collect_diagnostics.sh > diagnostics_$(date +%Y%m%d_%H%M%S).txt
```

---

**版本**：v1.0
**更新日期**：2026-03-03
