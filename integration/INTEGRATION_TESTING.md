# Model Integration & System Testing

## 概述

本目录包含模型集成和系统测试的完整工具集，用于将训练好的模型集成到现有系统并进行全面测试。

## 目录结构

```
integration/
├── update_model.py          # 模型更新脚本
├── test_inference.py        # 推理性能测试
├── test_e2e.py             # 端到端集成测试
├── test_performance.py      # 性能压力测试
├── run_all_tests.py        # 一键运行所有测试
├── requirements.txt         # Python依赖
└── README.md               # 本文档

test_results/
├── inference_report.md      # 推理测试报告
├── e2e_report.md           # 端到端测试报告
└── performance_report.md    # 性能测试报告
```

## 快速开始

### 1. 安装依赖

```bash
cd integration
pip install -r requirements.txt
```

### 2. 更新模型权重

```bash
# 从训练输出更新模型
python update_model.py ../mlops/training/runs/detect/train/weights/best.pt

# 或指定自定义路径
python update_model.py /path/to/your/best.pt --export-onnx
```

### 3. 启动后端服务

```bash
cd ../backend
uvicorn app.main:app --reload
```

### 4. 运行所有测试

```bash
cd ../integration
python run_all_tests.py
```

## 详细测试说明

### 推理性能测试

测试模型推理速度、延迟和准确性：

```bash
python test_inference.py \
    --weights ../vision/weights/detector_best.pt \
    --image ../test_data/sample.jpg \
    --device cuda \
    --output ../test_results/inference_report.md
```

**测试指标：**
- 单张图像推理时间
- 批量推理FPS
- P95/P99延迟
- 检测数量统计

**通过标准：**
- ✅ FPS >= 30
- ✅ 平均延迟 <= 200ms

### 端到端集成测试

测试完整业务流程：

```bash
python test_e2e.py \
    --backend-url http://localhost:8000 \
    --ws-url ws://localhost:8000/ws \
    --video ../test_data/sample.mp4 \
    --image ../test_data/sample.jpg \
    --output ../test_results/e2e_report.md
```

**测试流程：**
1. ✅ 健康检查
2. ✅ 视频上传 → AI分析 → 结果返回
3. ✅ 实时帧检测API
4. ✅ WebSocket实时推送
5. ✅ 通知系统

### 性能压力测试

测试系统并发能力和资源占用：

```bash
python test_performance.py \
    --backend-url http://localhost:8000 \
    --image ../test_data/sample.jpg \
    --concurrent 10 \
    --requests 100 \
    --cameras 10 \
    --duration 60 \
    --output ../test_results/performance_report.md
```

**测试场景：**
- 并发API请求测试
- 多摄像头同时推流模拟
- 系统资源监控

**通过标准：**
- ✅ 支持10+并发摄像头
- ✅ 成功率 >= 95%
- ✅ P95响应时间 <= 200ms
- ✅ 错误率 < 5%

## 测试报告

所有测试报告自动生成在 `test_results/` 目录：

### 推理测试报告示例

```markdown
# Inference Test Report

## Test Configuration
- Model: vision/weights/detector_best.pt
- Device: cuda

## Single Image Inference
- Inference Time: 25.3 ms
- FPS: 39.5
- Detections: 3

## Performance Metrics
- Average FPS: 38.2
- P95 Latency: 28.5 ms
- P99 Latency: 32.1 ms

✅ PASS: FPS >= 30
✅ PASS: Avg latency <= 200ms
```

### 性能测试报告示例

```markdown
# Performance Test Report

## Concurrent Requests Test
- Success Rate: 98.5%
- Throughput: 45.2 req/s
- P95 Response Time: 185 ms

## Multi-Camera Stress Test
- Number of Cameras: 10
- Total Throughput: 285 frames/s
- Error Rate: 1.2%

✅ PASS: Success rate >= 95%
✅ PASS: Supports 10+ concurrent cameras
```

## 故障排查

### 模型加载失败

```bash
# 检查权重文件
ls -lh vision/weights/detector_best.pt

# 验证CUDA可用性
python -c "import torch; print(torch.cuda.is_available())"

# 测试模型加载
python -c "from ultralytics import YOLO; YOLO('vision/weights/detector_best.pt')"
```

### 后端连接失败

```bash
# 检查后端是否运行
curl http://localhost:8000/health

# 查看后端日志
cd backend
tail -f logs/app.log

# 检查端口占用
netstat -an | grep 8000
```

### 性能不达标

**GPU利用率低：**
- 增加批处理大小
- 检查数据加载瓶颈
- 使用混合精度训练

**延迟过高：**
- 优化模型结构
- 考虑模型量化
- 使用TensorRT加速

**并发能力不足：**
- 增加worker数量
- 使用异步处理
- 优化数据库查询

## 高级用法

### 导出ONNX模型

```bash
python update_model.py best.pt --export-onnx
```

### 自定义测试配置

```python
# test_config.py
TEST_CONFIG = {
    "inference": {
        "device": "cuda",
        "batch_size": 8,
        "confidence_threshold": 0.5
    },
    "performance": {
        "concurrent_connections": 20,
        "test_duration": 120,
        "num_cameras": 15
    }
}
```

### 持续集成

```yaml
# .github/workflows/integration-test.yml
name: Integration Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Run integration tests
        run: |
          cd integration
          pip install -r requirements.txt
          python run_all_tests.py
```

## 性能基准

基于NVIDIA RTX 3090的参考性能：

| 指标 | 目标值 | 实际值 |
|------|--------|--------|
| 推理FPS | >= 30 | 38-45 |
| 平均延迟 | <= 200ms | 25-35ms |
| P95延迟 | <= 200ms | 28-40ms |
| 并发摄像头 | >= 10 | 12-15 |
| 成功率 | >= 95% | 98-99% |

## 注意事项

1. **测试环境**: 确保测试环境与生产环境配置一致
2. **测试数据**: 使用真实场景数据进行测试
3. **网络延迟**: 性能测试时注意网络因素影响
4. **资源限制**: 根据硬件配置调整并发参数
5. **长时间测试**: 进行长时间稳定性测试以发现内存泄漏

## 下一步

完成集成测试后：

1. ✅ 查看测试报告，确认所有指标达标
2. ✅ 修复发现的问题并重新测试
3. ✅ 更新部署文档
4. ✅ 准备生产环境部署
5. ✅ 设置监控和告警

## 联系支持

如有问题，请查看：
- 项目文档: `docs/`
- 部署指南: `DEPLOYMENT_GUIDE.md`
- 集成指南: `INTEGRATION_GUIDE.md`
