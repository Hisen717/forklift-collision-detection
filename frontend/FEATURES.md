# 前端仪表盘功能说明

## 已完成功能

### 1. 组件库 (components/)
- **VideoPlayer.tsx**: 基于 video.js 的视频播放器组件
- **MultiVideoPlayer.tsx**: 多路视频同步播放组件
- **CollisionTimeline.tsx**: 碰撞事件时间轴组件
- **RealtimeAlerts.tsx**: 实时报警通知组件
- **FleetManagement.tsx**: 车队管理表格组件
- **DrivingBehaviorChart.tsx**: 驾驶行为分析图表（柱状图）
- **SafetyScoreGauge.tsx**: 安全评分仪表盘（仪表图）
- **VideoPlaybackModal.tsx**: 视频回放弹窗（支持单路/多路切换）

### 2. 状态管理 (stores/)
- **collisionStore.ts**: 碰撞事件状态管理（使用 Zustand）
  - 碰撞列表管理
  - 实时报警队列管理
- **forkliftStore.ts**: 叉车状态管理
  - 叉车列表管理
  - 实时状态更新

### 3. WebSocket 服务 (services/)
- **websocket.ts**: WebSocket 连接管理
  - 自动重连机制
  - 事件订阅/取消订阅
  - 连接状态管理

### 4. 主管仪表盘 (pages/supervisor/Dashboard.tsx)
- 统计卡片：在线叉车、今日碰撞、本周碰撞、系统状态
- 实时报警通知（顶部显示）
- 碰撞趋势图表（7天折线图）
- 碰撞严重程度分布（饼图）
- 车队管理表格（实时状态更新）
- 碰撞事件时间轴
- 视频回放功能
- WebSocket 实时数据更新

### 5. 司机仪表盘 (pages/driver/Dashboard.tsx)
- 统计卡片：安全评分、安全驾驶天数、本月碰撞、安全排名
- 安全评分仪表盘（仪表图）
- 驾驶行为趋势图（折线图+柱状图）
- 驾驶行为分析（堆叠柱状图）
  - 超速次数
  - 急刹车次数
  - 急转弯次数
  - 安全距离不足次数
- 碰撞事件时间轴
- 安全改进建议列表
- 视频回放功能
- WebSocket 实时数据更新

## 技术栈
- React 18 + TypeScript
- Ant Design 5 (UI 组件库)
- ECharts (数据可视化)
- Video.js (视频播放)
- Zustand (状态管理)
- Socket.IO Client (WebSocket)
- React Router (路由)
- Axios (HTTP 客户端)
- Vite (构建工具)

## 响应式设计
- 使用 Ant Design 的 Grid 系统（Row/Col）
- 支持不同屏幕尺寸自适应
- 移动端友好的布局

## 实时功能
- WebSocket 连接自动管理
- 碰撞事件实时推送
- 叉车状态实时更新
- 实时报警通知（最多显示 10 条）
- 自动刷新仪表盘数据

## 安装和运行

```bash
# 安装依赖
cd frontend
npm install

# 配置环境变量
cp .env.example .env
# 编辑 .env 文件，设置 API 和 WebSocket 地址

# 开发模式
npm run dev

# 生产构建
npm run build

# 预览生产构建
npm run preview
```

## 环境变量
- `VITE_API_URL`: 后端 API 地址（默认: http://localhost:8000）
- `VITE_WS_URL`: WebSocket 服务地址（默认: http://localhost:8000）

## 待后端实现的 API 端点
- `GET /api/v1/dashboard/supervisor`: 主管仪表盘数据
- `GET /api/v1/dashboard/driver/:id`: 司机仪表盘数据
- `GET /api/v1/forklifts`: 叉车列表
- WebSocket 事件:
  - `collision_detected`: 碰撞检测事件
  - `forklift_status_update`: 叉车状态更新
