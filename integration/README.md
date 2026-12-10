# Integration Testing Suite

模型集成与系统测试工具集。

## 目录结构

```
integration/
├── update_model.py          # 模型更新脚本
├── test_inference.py        # 推理性能测试
├── test_e2e.py             # 端到端集成测试
├── test_performance.py      # 性能压力测试
├── requirements.txt         # 依赖包
└── README.md               # 本文档
```

## 安装依赖

```bash
cd integration
pip install -r requirements.txt
```

## 1. 模型更新

更新训练好的模型权重到系统：

```bash
# 基本用法
python update_model.py /path/to/best.pt

# 不备份旧模型
python update_model.py /path/to/best.pt --no-backup

# 同时导出ONNX格式
python update_model.py /path/to/best.pt --export-onnx

# 指定项目根目录
python update_model.py /path/to/best.pt --project-root /path/to/project
```

## 2. 推理测试

测试模型推理性能：

```bash
# 单张图像测试
python test_inference.py \
    --weights vision/weights/detector_best.pt \
    --image test_data/sample.jpg \
    --device cuda

# 批量推理测试
python test_inference.py \
    --weights vision/weights/detector_best.pt \
    --image-dir test_data/images/ \
    --device cuda

# 视频性能测试
python test_inference.py \
    --weights vision/weights/detector_best.pt \
    --video test_data/sample.mp4 \
    --output test_results/inference_report.md
```

**测试指标：**
- 推理速度 (FPS)
- 平均延迟 (ms)
- P95/P99延迟
- 检测数量

**通过标准：**
- FPS >= 30
- 平均延迟 <= 200ms

## 3. 端到端测试

测试完整业务流程：

```bash
# 启动后端服务
cd backend
uvicorn app.main:app --reload

# 运行E2E测试
python test_e2e.py \
    --backend-url http://localhost:8000 \
    --ws-url ws://localhost:8000/ws \
    --video test_data/sample.mp4 \
    --image test_data/sample.jpg \
    --output test_results/e2e_report.md
```

**测试流程：**
1. 健康检查
2. 视频上传 → 分析 → 结果
3. 实时帧检测
4. WebSocket推送
5. 通知系统

## 4. 性能测试

压力测试和并发测试：

```bash
# 并发请求测试
python test_performance.py \
    --backend-url http://localhost:8000 \
    --image test_data/sample.jpg \
    --concurrent 10 \
    --requests 100

# 多摄像头模拟
python test_performance.py \
    --backend-url http://localhost:8000 \
    --image test_data/sample.jpg \
    --cameras 10 \
    --duration 60 \
    --output test_results/performance_report.md
```

**测试场景：**
- 并发API请求
- 多摄像头同时推流
- 系统资源监控

**通过标准：**
- 支持10+并发摄像头
- 成功率 >= 95%
- P95响应时间 <= 200ms
- 错误率 < 5%

## 测试报告

所有测试报告保存在 `test_results/` 目录：

```
test_results/
├── inference_report.md          # 推理测试报告
├── inference_results.json       # 推理测试数据
├── e2e_report.md               # 端到端测试报告
├── performance_report.md        # 性能测试报告
└── performance_results.json     # 性能测试数据
```

## 完整测试流程

```bash
# 1. 更新模型
python update_model.py ../mlops/training/runs/detect/train/weights/best.pt

# 2. 推理测试
python test_inference.py \
    --weights ../vision/weights/detector_best.pt \
    --image ../test_data/sample.jpg \
    --video ../test_data/sample.mp4

# 3. 启动后端
cd ../backend
uvicorn app.main:app --reload &
cd ../integration

# 4. E2E测试
python test_e2e.py \
    --video ../test_data/sample.mp4 \
    --image ../test_data/sample.jpg

# 5. 性能测试
python test_performance.py \
    --image ../test_data/sample.jpg \
    --cameras 10 \
    --duration 60
```

## 故障排查

### 模型加载失败
- 检查权重文件路径
- 验证YOLO版本兼容性
- 确认CUDA可用性

### API测试失败
- 确认后端服务运行
- 检查端口占用
- 查看后端日志

### 性能不达标
- 检查GPU利用率
- 优化批处理大小
- 考虑模型量化

## 注意事项

1. **GPU内存**: 确保有足够GPU内存运行模型
2. **测试数据**: 使用真实场景数据测试
3. **网络延迟**: 性能测试时注意网络因素
4. **并发限制**: 根据硬件调整并发数
