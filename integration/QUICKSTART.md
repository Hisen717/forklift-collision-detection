# 模型集成测试 - 快速参考

## 一键测试

```bash
cd integration
python run_all_tests.py
```

## 单独测试

### 1. 推理性能
```bash
python test_inference.py \
    --weights ../vision/weights/detector_best.pt \
    --image test.jpg \
    --device cuda
```

### 2. 端到端
```bash
python test_e2e.py \
    --backend-url http://localhost:8000 \
    --image test.jpg
```

### 3. 性能压力
```bash
python test_performance.py \
    --image test.jpg \
    --cameras 10 \
    --duration 60
```

## 通过标准

- ✅ FPS >= 30
- ✅ 延迟 <= 200ms
- ✅ 成功率 >= 95%
- ✅ 支持10+摄像头

## 报告位置

- `test_results/inference_report.md`
- `test_results/e2e_report.md`
- `test_results/performance_report.md`
