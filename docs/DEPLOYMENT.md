# 部署指南

## 开发环境部署

### 前置要求
- Docker 20.10+
- Docker Compose 2.0+

### 快速启动

1. **克隆项目**
```bash
git clone <repository-url>
cd forklift-collision-detection
```

2. **配置环境变量**
```bash
cp .env.example .env
# 编辑 .env 文件，修改必要的配置
```

3. **启动所有服务**
```bash
docker-compose up -d
```

4. **查看日志**
```bash
docker-compose logs -f
```

5. **访问服务**
- 前端: http://localhost:3000
- 后端API: http://localhost:8000
- API文档: http://localhost:8000/docs
- MinIO控制台: http://localhost:9001

### 初始化数据库

```bash
# 进入后端容器
docker-compose exec backend bash

# 运行数据库迁移
alembic upgrade head

# 创建初始管理员用户（可选）
python scripts/create_admin.py
```

## 生产环境部署

### 使用Kubernetes

1. **准备Kubernetes集群**
```bash
# 确保kubectl已配置
kubectl cluster-info
```

2. **创建命名空间**
```bash
kubectl create namespace forklift-detection
```

3. **配置Secrets**
```bash
kubectl create secret generic forklift-secrets \
  --from-literal=database-url='postgresql://...' \
  --from-literal=secret-key='your-secret-key' \
  --from-literal=minio-access-key='...' \
  --from-literal=minio-secret-key='...' \
  -n forklift-detection
```

4. **部署应用**
```bash
kubectl apply -f k8s/ -n forklift-detection
```

5. **查看部署状态**
```bash
kubectl get pods -n forklift-detection
kubectl get services -n forklift-detection
```

### 使用Docker Compose（生产）

1. **创建生产配置**
```bash
cp docker-compose.yml docker-compose.prod.yml
# 编辑 docker-compose.prod.yml，移除开发相关配置
```

2. **构建生产镜像**
```bash
docker-compose -f docker-compose.prod.yml build
```

3. **启动服务**
```bash
docker-compose -f docker-compose.prod.yml up -d
```

## 云平台部署

### AWS部署

#### 使用ECS + RDS + S3

1. **创建RDS数据库**
```bash
aws rds create-db-instance \
  --db-instance-identifier forklift-db \
  --db-instance-class db.t3.medium \
  --engine postgres \
  --master-username admin \
  --master-user-password <password> \
  --allocated-storage 20
```

2. **创建S3存储桶**
```bash
aws s3 mb s3://forklift-videos
```

3. **创建ECS集群**
```bash
aws ecs create-cluster --cluster-name forklift-cluster
```

4. **部署任务定义**
```bash
aws ecs register-task-definition --cli-input-json file://ecs-task-definition.json
```

### 阿里云部署

#### 使用ACK + RDS + OSS

1. **创建RDS实例**
- 登录阿里云控制台
- 创建PostgreSQL 15实例
- 配置白名单和账号

2. **创建OSS存储桶**
```bash
aliyun oss mb oss://forklift-videos
```

3. **部署到ACK**
```bash
kubectl apply -f k8s/ -n forklift-detection
```

## 性能优化

### 数据库优化

1. **创建索引**
```sql
CREATE INDEX idx_collisions_time ON collisions(collision_time);
CREATE INDEX idx_collisions_driver ON collisions(driver_id);
CREATE INDEX idx_videos_status ON videos(status);
```

2. **配置连接池**
```python
# backend/app/core/database.py
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=20,
    max_overflow=40,
    pool_pre_ping=True
)
```

### 缓存优化

1. **启用Redis缓存**
```python
# 缓存热点数据
@cache(expire=300)
def get_dashboard_data():
    ...
```

2. **配置CDN**
- 将静态资源上传到CDN
- 配置前端使用CDN地址

### 视频处理优化

1. **使用GPU加���**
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

2. **分布式任务队列**
```bash
# 启动多个Celery worker
celery -A app.services.celery_app worker --concurrency=4
```

## 监控和日志

### Prometheus监控

1. **配置Prometheus**
```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'forklift-backend'
    static_configs:
      - targets: ['backend:8000']
```

2. **启动Prometheus**
```bash
docker run -d -p 9090:9090 \
  -v ./prometheus.yml:/etc/prometheus/prometheus.yml \
  prom/prometheus
```

### Grafana仪表盘

```bash
docker run -d -p 3001:3000 grafana/grafana
```

访问 http://localhost:3001，添加Prometheus数据源

### 日志聚合

使用ELK Stack:
```bash
docker-compose -f docker-compose.elk.yml up -d
```

## 备份和恢复

### 数据库备份

```bash
# 备份
docker-compose exec postgres pg_dump -U forklift_user forklift_db > backup.sql

# 恢复
docker-compose exec -T postgres psql -U forklift_user forklift_db < backup.sql
```

### 视频备份

```bash
# 使用MinIO客户端
mc mirror minio/forklift-videos /backup/videos
```

## 安全加固

1. **启用HTTPS**
```nginx
server {
    listen 443 ssl;
    ssl_certificate /etc/ssl/certs/cert.pem;
    ssl_certificate_key /etc/ssl/private/key.pem;
    ...
}
```

2. **配置防火墙**
```bash
ufw allow 80/tcp
ufw allow 443/tcp
ufw enable
```

3. **定期更新依赖**
```bash
pip install --upgrade -r requirements.txt
npm update
```

## 故障排查

### 常见问题

1. **数据库连接失败**
```bash
# 检查数据库状态
docker-compose ps postgres
docker-compose logs postgres
```

2. **视频上传失败**
```bash
# 检查MinIO状态
docker-compose ps minio
docker-compose logs minio
```

3. **AI模型加载失败**
```bash
# 检查模型文件
ls -lh backend/ai/models/
# 下载模型
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

## 扩展阅读

- [Docker官方文档](https://docs.docker.com/)
- [Kubernetes官方文档](https://kubernetes.io/docs/)
- [FastAPI部署指南](https://fastapi.tiangolo.com/deployment/)
