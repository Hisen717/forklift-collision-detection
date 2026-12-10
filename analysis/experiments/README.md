# 实验评估模块

本模块用于叉车碰撞检测系统的可行性验证和性能评估。

## 功能特性

### 1. 评估指标计算 (`metrics.py`)
- 准确率、精确率、召回率、F1分数
- 宏平均和加权平均指标
- 推理时间统计（平均、标准差、最小/最大）
- 内存占用监控（CPU和GPU）
- 混淆矩阵生成
- 分类报告
- ROC曲线和PR曲线数据

### 2. 消融实验 (`ablation_study.py`)
验证各模块的贡献：
- **单模态 vs 多模态**：仅视频 vs 视频+传感器+环境
- **时序推理**：有无时序因果推理模块
- **对比学习**：有无对比学习框架
- **双摄像头融合**：单摄像头 vs 双摄像头时空融合
- **注意力机制**：有无注意力机制

实验配置：
- `baseline`: 完整模型（所有模块启用）
- `video_only`: 仅视频模态
- `sensor_only`: 仅传感器模态
- `no_temporal`: 无时序推理
- `no_contrastive`: 无对比学习
- `single_camera`: 单摄像头
- `no_attention`: 无注意力机制
- `no_environment`: 无环境数据
- `minimal`: 最小配置

### 3. 性能基准测试 (`benchmark.py`)
测试不同场景下的性能：
- **低复杂度**：单个叉车，空旷环境
- **中等复杂度**：2-3个叉车，少量行人
- **高复杂度**：多个叉车，多个行人，拥挤环境
- **高分辨率**：4K视频处理
- **低分辨率**：720p视频处理
- **高帧率**：60fps处理
- **实时处理**：模拟实际部署环境（5分钟连续处理）

性能指标：
- 平均/最小/最大FPS
- 延迟分布（P50/P95/P99）
- CPU和内存使用率
- GPU使用率和显存占用
- 吞吐量

### 4. 结果可视化 (`visualizer.py`)
- 混淆矩阵热图
- ROC曲线（支持多类别）
- PR曲线（精确率-召回率）
- 分类报告热图
- 消融实验对比图
- 基准测试结果图
- 训练曲线

### 5. 实验运行器 (`experiment_runner.py`)
协调整个评估流程：
1. 基础评估（测试集上的完整指标）
2. 消融实验（可选）
3. 性能基准测试（可选）
4. 可视化生成（可选）
5. 综合报告生成

## 使用方法

### 基础使用

```python
from analysis.experiments import ExperimentRunner
from torch.utils.data import DataLoader

# 准备数据
train_loader = DataLoader(train_dataset, batch_size=32)
val_loader = DataLoader(val_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

# 创建实验运行器
runner = ExperimentRunner(
    model=your_model,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    num_classes=24,
    class_names=class_names,
    device='cuda',
    output_dir='./experiment_results'
)

# 运行完整评估
results = runner.run_full_evaluation(
    run_ablation=True,
    run_benchmark=True,
    generate_visualizations=True
)
```

### 命令行使用

```bash
# 基础评估
python analysis/experiments/run_experiments.py \
    --model_path ./models/best_model.pth \
    --data_dir ./datasets \
    --output_dir ./experiment_results

# 完整评估（包含消融实验和基准测试）
python analysis/experiments/run_experiments.py \
    --model_path ./models/best_model.pth \
    --data_dir ./datasets \
    --output_dir ./experiment_results \
    --run_ablation \
    --run_benchmark \
    --generate_viz \
    --batch_size 32 \
    --device cuda
```

### 单独使用各模块

#### 1. 指标计算

```python
from analysis.experiments import MetricsCalculator

calculator = MetricsCalculator(num_classes=24, class_names=class_names)

# 添加推理记录
for sample_id, true_label, pred_label, pred_probs, time, memory in results:
    calculator.add_inference_record(
        sample_id=sample_id,
        true_label=true_label,
        pred_label=pred_label,
        pred_probs=pred_probs,
        inference_time=time,
        memory_usage=memory
    )

# 计算指标
metrics = calculator.calculate_metrics()

# 打印摘要
print(calculator.get_summary(metrics))
```

#### 2. 消融实验

```python
from analysis.experiments import AblationStudy

ablation = AblationStudy(
    model_class=YourModelClass,
    data_loader=test_loader,
    device='cuda',
    num_classes=24
)

# 运行所有实验
results = ablation.run_all_experiments()

# 生成报告
ablation.generate_report('./ablation_report.txt')
ablation.save_results('./ablation_results.json')
```

#### 3. 性能基准测试

```python
from analysis.experiments import PerformanceBenchmark

benchmark = PerformanceBenchmark(
    model=your_model,
    device='cuda',
    target_latency=15.0,  # 15秒
    min_fps=1.0
)

# 运行所有基准测试
results = benchmark.run_all_benchmarks()

# 生成报告
benchmark.generate_report('./benchmark_report.txt')
benchmark.save_results('./benchmark_results.json')
```

#### 4. 可视化

```python
from analysis.experiments import ExperimentVisualizer

visualizer = ExperimentVisualizer(output_dir='./visualizations')

# 混淆矩阵
visualizer.plot_confusion_matrix(
    cm=confusion_matrix,
    class_names=class_names,
    save_path='./confusion_matrix.png'
)

# ROC曲线
visualizer.plot_roc_curves(
    roc_data=roc_data,
    save_path='./roc_curves.png'
)

# 消融实验对比
visualizer.plot_ablation_comparison(
    ablation_results=results,
    save_path='./ablation_comparison.png'
)
```

## 输出结果

实验结果保存在 `output_dir/YYYYMMDD_HHMMSS/` 目录下：

```
experiment_results/
└── 20260309_120000/
    ├── base_metrics.json              # 基础评估指标
    ├── confusion_matrix.npy           # 混淆矩阵
    ├── classification_report.json     # 分类报告
    ├── ablation_report.txt            # 消融实验报告
    ├── ablation_results.json          # 消融实验结果
    ├── benchmark_report.txt           # 基准测试报告
    ├── benchmark_results.json         # 基准测试结果
    ├── comprehensive_report.txt       # 综合报告
    └── visualizations/                # 可视化图表
        ├── confusion_matrix.png
        ├── roc_curves.png
        ├── pr_curves.png
        ├── classification_report.png
        ├── ablation_comparison.png
        └── benchmark_results.png
```

## 评估标准

### 分类性能
- **优秀**：准确率 ≥ 90%, F1 ≥ 85%
- **良好**：准确率 80-90%, F1 75-85%
- **需改进**：准确率 < 80%, F1 < 75%

### 推理性能
- **目标**：5-15秒推理时间
- **优秀**：< 5秒
- **满足要求**：5-15秒
- **需优化**：> 15秒

### 资源占用
- **内存**：< 2GB
- **GPU显存**：< 4GB
- **CPU使用率**：< 80%

## 依赖项

```
torch>=1.9.0
numpy>=1.19.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
seaborn>=0.11.0
psutil>=5.8.0
```

## 注意事项

1. 确保有足够的磁盘空间存储实验结果
2. 消融实验和基准测试可能需要较长时间
3. 建议在GPU上运行以获得准确的性能数据
4. 实际使用时需要替换 `DummyModel` 和 `DummyDataset` 为真实模型和数据集
5. 可视化需要中文字体支持（SimHei或其他中文字体）

## 扩展

可以通过以下方式扩展功能：

1. 添加新的消融实验配置
2. 定义新的基准测试场景
3. 实现自定义可视化
4. 添加新的评估指标
5. 集成到CI/CD流程中

## 技术支持

如有问题，请查看：
- 项目文档：`/docs`
- 示例代码：`/examples`
- 问题追踪：GitHub Issues
