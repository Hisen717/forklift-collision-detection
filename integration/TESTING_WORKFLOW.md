# 完整测试流程

## 前置准备

1. **安装依赖**
```bash
cd integration
pip install -r requirements.txt
```

2. **准备测试数据**
```bash
# 创建测试数据目录
mkdir -p ../test_data/images
mkdir -p ../test_data/test_dataset/images
mkdir -p ../test_data/test_dataset/labels

# 放置测试图片和视频
# - test_data/sample.jpg
# - test_data/sample.mp4
# - test_data/test_dataset/ (带标注的测试集)
```

3. **启动后端服务**
```bash
cd ../backend
uvicorn app.main:app --reload &
cd ../integration
```

## 完整测试流程

### 步骤1: 更新模型权重

```bash
# 从训练输出更新模型
python update_model.py ../mlops/training/runs/detect/train/weights/best.pt

# 验证模型加载
python -c "from ultralytics import YOLO; YOLO('../vision/weights/detector_best.pt')"
```

### 步骤2: 模型转换与优化

```bash
# 导出ONNX并进行性能对比
python model_converter.py \
    ../vision/weights/detector_best.pt \
    --export-onnx \
    --benchmark \
    --compare \
    --output ../test_results/conversion_report.md
```

**预期输出**:
- ONNX模型文件
- 性能基准测试结果
- 格式对比报告

### 步骤3: 推理性能测试

```bash
# 单张图像和批量推理测试
python test_inference.py \
    --weights ../vision/weights/detector_best.pt \
    --image ../test_data/sample.jpg \
    --device cuda \
    --output ../test_results/inference_report.md
```

**检查点**:
- ✅ FPS >= 30
- ✅ 平均延迟 <= 200ms
- ✅ P95延迟 <= 200ms

### 步骤4: 准确率评估

```bash
# 在测试集上评估准确率
python evaluate_accuracy.py \
    --weights ../vision/weights/detector_best.pt \
    --test-data ../test_data/test_dataset \
    --device cuda \
    --output ../test_results/accuracy_report.md
```

**检查点**:
- ✅ mAP >= 0.7
- ✅ 碰撞检测准确率 >= 0.8
- ✅ 误报率 <= 0.1

### 步骤5: 端到端集成测试

```bash
# 测试完整业务流程
python test_e2e.py \
    --backend-url http://localhost:8000 \
    --ws-url ws://localhost:8000/ws \
    --video ../test_data/sample.mp4 \
    --image ../test_data/sample.jpg \
    --output ../test_results/e2e_report.md
```

**检查点**:
- ✅ 健康检查通过
- ✅ 视频上传成功
- ✅ AI分析完成
- ✅ WebSocket推送正常
- ✅ 通知系统工作

### 步骤6: 性能压力测试

```bash
# 并发和多摄像头压力测试
python test_performance.py \
    --backend-url http://localhost:8000 \
    --image ../test_data/sample.jpg \
    --concurrent 10 \
    --requests 100 \
    --cameras 10 \
    --duration 60 \
    --output ../test_results/performance_report.md
```

**检查点**:
- ✅ 成功率 >= 95%
- ✅ P95响应时间 <= 200ms
- ✅ 支持10+并发摄像头
- ✅ 错误率 < 5%

### 步骤7: 一键运行所有测试

```bash
# 自动运行所有测试
python run_all_tests.py
```

## 测试报告

所有测试完成后，查看报告：

```bash
cd ../test_results

# 查看所有报告
ls -lh *.md

# 报告列表：
# - inference_report.md      # 推理性能
# - conversion_report.md     # 模型转换
# - accuracy_report.md       # 准确率评估
# - e2e_report.md           # 端到端测试
# - performance_report.md    # 性能压力测试
```

## 通过标准总结

### 推理性能
- ✅ FPS >= 30
- ✅ 平均延迟 <= 200ms
- ✅ P95延迟 <= 200ms

### 模型准确率
- ✅ mAP >= 0.7
- ✅ 碰撞检测准确率 >= 0.8
- ✅ 误报率 <= 0.1

### 系统性能
- ✅ API成功率 >= 95%
- ✅ P95响应时间 <= 200ms
- ✅ 支持10+并发摄像���
- ✅ 错误率 < 5%

## 故障排查

### 模型加载失败
```bash
# 检查CUDA
python -c "import torch; print(torch.cuda.is_available())"

# 检查模型文件
ls -lh ../vision/weights/detector_best.pt

# 测试加载
python -c "from ultralytics import YOLO; m=YOLO('../vision/weights/detector_best.pt'); print('OK')"
```

### 后端连接失败
```bash
# 检查后端状态
curl http://localhost:8000/health

# 查看后端日志
tail -f ../backend/logs/app.log

# 重启后端
cd ../backend
pkill -f uvicorn
uvicorn app.main:app --reload &
```

### 测试数据缺失
```bash
# 创建测试数据目录
mkdir -p ../test_data/{images,videos,test_dataset/{images,labels}}

# 生成测试图片（如果没有真实数据）
python -c "
import cv2
import numpy as np
img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
cv2.imwrite('../test_data/sample.jpg', img)
print('Test image created')
"
```

### ONNX导出失败
```bash
# 安装ONNX依赖
pip install onnx onnxruntime

# 检查ONNX版本
python -c "import onnx; print(onnx.__version__)"

# 简化导出（不使用动态轴）
python model_converter.py best.pt --export-onnx
```

## 下一步

测试全部通过后：

1. ✅ 查看所有测试报告
2. ✅ 记录性能基准数据
3. ✅ 更新API文档
4. ✅ 准备生产部署
5. ✅ 配置监控告警

## 持续集成

将测试集成到CI/CD流程：

```yaml
# .github/workflows/integration-test.yml
name: Integration Tests
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2

      - name: Setup Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.9'

      - name: Install dependencies
        run: |
          cd integration
          pip install -r requirements.txt

      - name: Run tests
        run: |
          cd integration
          python run_all_tests.py

      - name: Upload reports
        uses: actions/upload-artifact@v2
        with:
          name: test-reports
          path: test_results/*.md
```
