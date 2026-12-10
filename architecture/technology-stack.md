# 技术选型与决策

## 1. 技术栈总览

### 1.1 后端技术栈

| 组件 | 技术选型 | 版本 | 选型理由 |
|------|---------|------|---------|
| Web框架 | FastAPI | 0.109+ | 高性能、异步支持、自动API文档 |
| 编程语言 | Python | 3.11+ | AI生态丰富、开发效率高 |
| 数据库 | PostgreSQL + TimescaleDB | 15+ | 关系型+时序数据支持 |
| 缓存 | Redis | 7+ | 高性能、支持多种数据结构 |
| 对象存储 | MinIO | Latest | S3兼容、私有化部署 |
| 消息队列 | Celery + Redis | 5.3+ | 成熟稳定、Python生态好 |
| ORM | SQLAlchemy | 2.0+ | 功能强大、异步支持 |
| 数据迁移 | Alembic | 1.13+ | SQLAlchemy官方工具 |
| 数据验证 | Pydantic | 2.5+ | 类型安全、性能优秀 |

### 1.2 AI/ML技术栈

| 组件 | 技术选型 | 版本 | 选型理由 |
|------|---------|------|---------|
| 目标检测 | YOLOv8 | Latest | 实时性好、准确率高 |
| 深度学习框架 | PyTorch | 2.1+ | 灵活、社区活跃 |
| 推理引擎 | ONNX Runtime | 1.16+ | 跨平台、性能优化 |
| 计算机视觉 | OpenCV | 4.8+ | 功能全面、性能稳定 |
| 视频处理 | FFmpeg | 6.0+ | 格式支持全、性能强 |
| 目标跟踪 | DeepSORT | - | 多目标跟踪效果好 |
| 异常检测 | Scikit-learn | 1.3+ | 经典算法库 |

### 1.3 前端技术栈

| 组件 | 技术选型 | 版本 | 选型理由 |
|------|---------|------|---------|
| 框架 | React | 18+ | 生态成熟、性能优秀 |
| 语言 | TypeScript | 5.0+ | 类型安全、开发体验好 |
| 构建工具 | Vite | 5.0+ | 快速、现代化 |
| UI组件库 | Ant Design | 5.12+ | 企业级、组件丰富 |
| 状态管理 | Zustand | 4.4+ | 轻量、简单易用 |
| 数据可视化 | ECharts | 5.4+ | 功能强大、中文友好 |
| 实时通信 | Socket.io-client | 4.6+ | 实时推送、自动重连 |
| 视频播放 | Video.js | 8.6+ | 功能全面、可扩展 |
| HTTP客户端 | Axios | 1.6+ | 功能完善、拦截器支持 |
| 路由 | React Router | 6.20+ | 官方推荐、功能完整 |

### 1.4 基础设施技术栈

| 组件 | 技术选型 | 版本 | 选型理由 |
|------|---------|------|---------|
| 容器化 | Docker | 24.0+ | 标准化部署 |
| 容器编排 | Kubernetes | 1.28+ | 生产级编排 |
| 反向代理 | Nginx | 1.25+ | 高性能、稳定 |
| 监控 | Prometheus + Grafana | Latest | 开源、功能强大 |
| 日志 | ELK Stack | 8.11+ | 日志聚合分析 |
| 链路追踪 | Jaeger | 1.52+ | 分布式追踪 |
| CI/CD | GitHub Actions | - | 集成方便、免费 |

## 2. 详细技术决策

### 2.1 为什么选择FastAPI而不是Flask/Django？

**FastAPI优势**：
- ✅ 原生异步支持，性能优于Flask
- ✅ 自动生成OpenAPI文档（Swagger UI）
- ✅ 基于Pydantic的数据验证，类型安全
- ✅ 现代化的Python特性（类型提示）
- ✅ WebSocket支持良好

**对比**：
```python
# FastAPI - 简洁且类型安全
@app.post("/videos/upload")
async def upload_video(
    file: UploadFile,
    camera_id: int,
    db: Session = Depends(get_db)
) -> VideoResponse:
    video = await save_video(file, camera_id, db)
    return video

# Flask - 需要手动验证
@app.route("/videos/upload", methods=["POST"])
def upload_video():
    file = request.files.get('file')
    camera_id = request.form.get('camera_id')
    # 需要手动验证类型和必填项
    if not file or not camera_id:
        return {"error": "Missing parameters"}, 400
    ...
```

### 2.2 为什么选择PostgreSQL + TimescaleDB？

**PostgreSQL优势**：
- ✅ 功能强大的关系型数据库
- ✅ 支持JSON、数组等复杂类型
- ✅ 事务支持完善
- ✅ 扩展性好（PostGIS、TimescaleDB）

**TimescaleDB优势**：
- ✅ 专为时序数据优化
- ✅ 自动分区管理
- ✅ 高效的时间范围查询
- ✅ 兼容PostgreSQL生态

**适用场景**：
- 叉车位置轨迹（时序数据）
- 传感器数据（时序数据）
- 系统性能指标（时序数据）
- 碰撞事件（关系型数据）

### 2.3 为什么选择MinIO而不是云存储？

**MinIO优势**：
- ✅ S3兼容API，易于迁移
- ✅ 私有化部署，数据安全
- ✅ 高性能，支持分布式
- ✅ 开源免费

**对比云存储**：
- 成本：大量视频存储，MinIO更经济
- 安全：敏感视频数据，私有化更安全
- 控制：完全掌控存储系统
- 迁移：S3兼容，随时可迁移到云

### 2.4 为什么选择Celery而不是RQ/Dramatiq？

**Celery优势**：
- ✅ 功能最完善（定时任务、链式任务、分组）
- ✅ 社区最活跃，文档丰富
- ✅ 支持多种broker（Redis、RabbitMQ）
- ✅ 监控工具完善（Flower）

**配置示例**：
```python
# celery_app.py
from celery import Celery

app = Celery(
    'forklift_detection',
    broker='redis://localhost:6379/0',
    backend='redis://localhost:6379/0'
)

app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='Asia/Shanghai',
    enable_utc=True,
    task_routes={
        'app.services.video_processor.*': {'queue': 'video_analysis'},
        'app.services.notification_service.*': {'queue': 'notifications'},
    }
)
```

### 2.5 为什么选择YOLOv8？

**YOLOv8优势**：
- ✅ 最新版本，性能和准确率最优
- ✅ 易于使用（Ultralytics库）
- ✅ 支持多种任务（检测、分割、分类）
- ✅ 模型尺寸可选（n/s/m/l/x）
- ✅ 导出ONNX方便部署

**性能对比**：
| 模型 | mAP | FPS (GPU) | 参数量 | 推荐场景 |
|------|-----|-----------|--------|---------|
| YOLOv8n | 37.3 | 80+ | 3.2M | 边缘设备 |
| YOLOv8s | 44.9 | 60+ | 11.2M | 实时检测 |
| YOLOv8m | 50.2 | 40+ | 25.9M | 平衡性能 |
| YOLOv8l | 52.9 | 30+ | 43.7M | 高精度 |

**推荐配置**：
- 云端分析：YOLOv8m（平衡性能和准确率）
- 实时流分析：YOLOv8s（保证实时性）
- 边缘设备：YOLOv8n（资源受限）

### 2.6 为什么选择React而不是Vue/Angular？

**React优势**：
- ✅ 生态最丰富（组件库、工具链）
- ✅ 企业级应用广泛使用
- ✅ TypeScript支持最好
- ✅ 性能优秀（虚拟DOM优化）
- ✅ 学习资源丰富

**Ant Design选择**：
- ✅ 企业级UI组件库
- ✅ 中文文档友好
- ✅ 组件丰富（表格、表单、图表）
- ✅ 设计规范完善

### 2.7 为什么选择Kubernetes？

**Kubernetes优势**：
- ✅ 行业标准，生态成熟
- ✅ 自动扩缩容（HPA）
- ✅ 服务发现和负载均衡
- ✅ 滚动更新和回滚
- ✅ 配置管理（ConfigMap、Secret）

**适用场景**：
- 生产环境部署
- 多服务编排
- 高可用保证
- 弹性伸缩

**开发环境**：
- 使用Docker Compose（简单快速）
- 本地开发无需Kubernetes

## 3. 版本兼容性

### 3.1 Python依赖版本

```txt
# requirements.txt
fastapi==0.109.0
uvicorn[standard]==0.27.0
sqlalchemy==2.0.25
alembic==1.13.1
pydantic==2.5.3
pydantic-settings==2.1.0

# 数据库
asyncpg==0.29.0
psycopg2-binary==2.9.9
redis==5.0.1

# AI/ML
torch==2.1.2
torchvision==0.16.2
ultralytics==8.1.0
opencv-python==4.8.1.78
onnxruntime==1.16.3
scikit-learn==1.3.2

# 任务队列
celery==5.3.4
flower==2.0.1

# 对象存储
minio==7.2.3

# 工具
python-multipart==0.0.6
python-jose[cryptography]==3.3.0
passlib[bcrypt]==1.7.4
python-dotenv==1.0.0
```

### 3.2 前端依赖版本

```json
{
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "react-router-dom": "^6.20.0",
    "typescript": "^5.0.0",
    "antd": "^5.12.0",
    "zustand": "^4.4.0",
    "axios": "^1.6.0",
    "socket.io-client": "^4.6.0",
    "echarts": "^5.4.0",
    "echarts-for-react": "^3.0.0",
    "video.js": "^8.6.0",
    "dayjs": "^1.11.0"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^4.2.0",
    "vite": "^5.0.0",
    "eslint": "^8.55.0",
    "prettier": "^3.1.0"
  }
}
```

## 4. 开发工具推荐

### 4.1 后端开发

- **IDE**: PyCharm Professional / VS Code
- **API测试**: Postman / Insomnia
- **数据库工具**: DBeaver / pgAdmin
- **Redis工具**: RedisInsight
- **代码格式化**: Black + isort
- **代码检查**: Pylint + mypy
- **测试框架**: pytest + pytest-asyncio

### 4.2 前端开发

- **IDE**: VS Code
- **浏览器**: Chrome DevTools
- **状态调试**: React DevTools
- **API Mock**: MSW (Mock Service Worker)
- **代码格式化**: Prettier
- **代码检查**: ESLint
- **测试框架**: Vitest + React Testing Library

### 4.3 DevOps工具

- **容器管理**: Docker Desktop / Rancher Desktop
- **K8s管理**: Lens / K9s
- **监控**: Grafana + Prometheus
- **日志**: Kibana
- **CI/CD**: GitHub Actions
- **代码仓库**: GitHub / GitLab

## 5. 性能基准

### 5.1 API性能目标

| 接口类型 | 响应时间 | QPS | 说明 |
|---------|---------|-----|------|
| 认证接口 | < 100ms | 1000+ | 高频访问 |
| 查询接口 | < 200ms | 500+ | 带缓存 |
| 上传接口 | < 5s | 100+ | 视频上传 |
| 分析接口 | < 30s | 50+ | AI分析 |

### 5.2 AI推理性能

| 模型 | 输入尺寸 | GPU推理 | CPU推理 | 说明 |
|------|---------|---------|---------|------|
| YOLOv8n | 640x640 | 2ms | 50ms | 边缘设备 |
| YOLOv8s | 640x640 | 3ms | 80ms | 实时流 |
| YOLOv8m | 640x640 | 5ms | 150ms | 云端分析 |

**硬件要求**：
- GPU: NVIDIA RTX 3060 或更高
- CPU: 8核心以上
- 内存: 16GB以上
- 存储: SSD 500GB以上

### 5.3 数据库性能

**查询性能目标**：
- 简单查询: < 10ms
- 复杂查询: < 100ms
- 聚合查询: < 500ms
- 全文搜索: < 200ms

**优化策略**：
- 索引优化
- 查询缓存（Redis）
- 读写分离
- 分区表

## 6. 安全考虑

### 6.1 认证与授权

- **JWT Token**: 无状态认证
- **RBAC**: 基于角色的访问控制
- **密码加密**: bcrypt
- **Token刷新**: Refresh Token机制

### 6.2 数据安全

- **传输加密**: HTTPS/TLS 1.3
- **存储加密**: AES-256
- **敏感数据**: 环境变量管理
- **SQL注入**: ORM参数化查询

### 6.3 API安全

- **限流**: 基于IP和用户的限流
- **CORS**: 配置允许的源
- **CSRF**: Token验证
- **XSS**: 输入过滤和输出转义

## 7. 可扩展性设计

### 7.1 水平扩展

- **无状态服务**: 所有服务无状态设计
- **负载均衡**: Nginx + Kubernetes Service
- **会话管理**: Redis集中存储
- **文件存储**: MinIO分布式部署

### 7.2 垂直扩展

- **AI服务**: 支持GPU资源配置
- **数据库**: 支持更大内存和CPU
- **缓存**: Redis集群模式

### 7.3 模块化设计

- **插件化通知**: 易于添加新通知渠道
- **模型热更新**: 支持在线更新AI模型
- **多租户**: 支持多仓库隔离

## 8. 技术债务管理

### 8.1 已知限制

- 视频处理暂不支持4K分辨率（性能考虑）
- AI模型暂不支持在线学习（需要离线训练）
- 实时流分析延迟约2-3秒（网络和处理延迟）

### 8.2 未来优化方向

- 引入边缘AI推理（减少云端压力）
- 支持联邦学习（多仓库协同训练）
- 引入流式处理框架（Kafka + Flink）
- 支持多模态分析（视频+传感器数据）
