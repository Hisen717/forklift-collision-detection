# 叉车碰撞检测与分析系统

基于计算机视觉与深度学习的仓库叉车安全监控项目，包含视频目标检测、碰撞事件分析、驾驶行为评估、通知服务和前后端应用。

本仓库是公开精简版，仅保留可复用的代码、配置、测试和执行入口。论文稿件、期刊投稿材料、审稿回复、论文图表、原始实验数据、模型权重和内部部署资料不在此仓库中。

## 主要功能

- YOLOv8 视频目标检测与多摄像头分析
- 碰撞事件、风险等级和异常驾驶行为识别
- 多模态融合、可解释性分析和安全评分
- FastAPI 后端、React 前端和多渠道通知服务
- Docker Compose 本地部署与自动化测试

## 目录概览

```text
.
├── backend/              # FastAPI 后端
├── frontend/             # React 前端
├── analysis/             # 检测、融合、根因分析和可解释性
├── vision/               # 视觉模型与训练代码
├── sensor_analysis/      # 传感器时序模型代码
├── notification-service/ # 告警通知服务
├── edge-device/          # 边缘设备端代码
├── cloud_training/       # 云端训练与评估代码
├── tests/                # 自动化测试
└── docs/                 # 使用和接口文档
```

## 快速开始

### Docker

```bash
docker compose up -d
```

启动后可访问：

- 前端：`http://localhost:3000`
- 后端 API：`http://localhost:8000`
- API 文档：`http://localhost:8000/docs`
- MinIO 控制台：`http://localhost:9001`

### 后端本地开发

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Windows 激活虚拟环境时使用 `.venv\Scripts\activate`。

### 前端本地开发

```bash
cd frontend
npm install
npm run dev
```

## 配置

复制 `.env.example` 为本地 `.env`，并按实际环境填写数据库、对象存储、JWT 和通知服务配置。不要提交真实 `.env`、API 密钥或服务器凭据。

## 数据与模型

本仓库不包含原始视频、训练数据集、模型权重和运行输出。相关文件应按各模块 README 中的目录约定单独准备。

## 测试

```bash
python -m pytest
```

## 说明

本仓库只用于公开项目代码。研究和投稿材料由独立的私有仓库维护。
