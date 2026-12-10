# 可解释性量化评估系统

## 概述

本系统实现了对Grad-CAM++和SHAP等可解释性方法的客观量化评估，包括以下指标：

- **Insertion Score (↑)**: 按重要性从高到低逐步插入特征，测量预测置信度的增长速度
- **Deletion Score (↓)**: 按重要性从高到低逐步删除特征，测量预测置信度的下降速度
- **Faithfulness (↑)**: 解释权重与实际特征重要性的Spearman相关系数
- **Complexity (↓)**: 解释中显著非零权重的数量

## 文件结构

```
analysis/explainability/
├── quantitative_eval.py          # 核心评估指标实现
├── quantitative_visualizer.py    # 可视化工具
├── run_quantitative_eval.py      # 主评估脚本
└── QUANTITATIVE_EVAL_README.md   # 本文档
```

## 安装依赖

```bash
pip install torch numpy scipy matplotlib seaborn tqdm
pip install shap  # 可选，用于SHAP分析
```

## 使用方法

### 1. 基本使用

```bash
python analysis/explainability/run_quantitative_eval.py \
    --model_path models/collision_detector.pth \
    --data_path data/test \
    --output_dir results/explainability \
    --num_samples 50
```

### 2. 参数说明

- `--model_path`: 训练好的模型路径
- `--data_path`: 测试数据集路径
- `--output_dir`: 结果保存目录
- `--num_samples`: 评估样本数量（默认50）
- `--device`: 运行设备（cuda/cpu，默认自动检测）

### 3. 输出文件

评估完成后，会在`output_dir`生成以下文件：

```
results/explainability/
├── metrics.json                              # 量化指标JSON
├── comparison_table.md                       # 对比表格（Markdown）
└── visualizations/
    ├── insertion_deletion_curves.png         # Insertion/Deletion曲线
    ├── metrics_comparison.png                # 指标对比柱状图
    ├── complexity_comparison.png             # 复杂度对比
    ├── heatmap_example.png                   # 热力图示例
    └── shap_feature_importance.png           # SHAP特征重要性（如适用）
```

## 代码示例

### 在Python中使用

```python
import torch
from analysis.explainability.quantitative_eval import QuantitativeEvaluator
from analysis.explainability.gradcam import GradCAMPlusPlus

# 加载模型
model = torch.load('models/collision_detector.pth')
model.eval()

# 初始化评估器
evaluator = QuantitativeEvaluator(model, device='cuda', num_steps=50)

# 初始化Grad-CAM++
gradcam = GradCAMPlusPlus(model)

# 评估单个样本
input_tensor = torch.randn(1, 3, 224, 224)
heatmap = gradcam.generate_heatmap(input_tensor)

# 计算指标
insertion_auc, insertion_curve = evaluator.insertion_score(input_tensor, heatmap)
deletion_auc, deletion_curve = evaluator.deletion_score(input_tensor, heatmap)
faithfulness = evaluator.faithfulness_score(input_tensor, heatmap)
complexity = evaluator.complexity_score(heatmap)

print(f"Insertion: {insertion_auc:.4f}")
print(f"Deletion: {deletion_auc:.4f}")
print(f"Faithfulness: {faithfulness:.4f}")
print(f"Complexity: {complexity}")
```

### 评估完整数据集

```python
from analysis.explainability.quantitative_eval import QuantitativeEvaluator
from analysis.explainability.quantitative_visualizer import QuantitativeVisualizer

# 初始化
evaluator = QuantitativeEvaluator(model)
visualizer = QuantitativeVisualizer('results/explainability/visualizations')

# 在数据集上评估
results = evaluator.evaluate_on_dataset(
    dataloader=test_loader,
    gradcam_explainer=gradcam,
    shap_explainer=shap_analyzer,
    max_samples=100
)

# 生成可视化
visualizer.plot_insertion_deletion_curves(
    insertion_curves={'Grad-CAM++': results['Grad-CAM++'].insertion_curve},
    deletion_curves={'Grad-CAM++': results['Grad-CAM++'].deletion_curve}
)
```

## 指标解释

### Insertion Score (越高越好)

- 从空白输入开始，按重要性从高到低逐步插入特征
- 测量预测置信度的增长曲线
- 计算曲线下面积（AUC）
- **理想情况**: 快速增长，AUC接近1.0
- **含义**: 解释方法能准确识别最重要的特征

### Deletion Score (越低越好)

- 从完整输入开始，按重要性从高到低逐步删除特征
- 测量预测置信度的下降曲线
- 计算曲线下面积（AUC）
- **理想情况**: 快速下降，AUC接近0.0
- **含义**: 删除重要特征会显著降低预测置信度

### Faithfulness (越高越好)

- 计算解释权重与实际特征重要性的Spearman相关系数
- 范围: [-1, 1]
- **理想情况**: 接近1.0
- **含义**: 解释权重与实际重要性高度一致

### Complexity (越低越好)

- 统计解释中显著非零权重的数量
- **理想情况**: 较小的数值
- **含义**: 解释更简洁、易于理解

## 实验结果示例

### 量化指标对比

| Method      | Insertion↑ | Deletion↓ | Faithfulness↑ | Complexity↓ |
|-------------|-----------|-----------|---------------|-------------|
| Grad-CAM++  | 0.7845    | 0.2341    | 0.6523        | 1247        |
| SHAP        | 0.8123    | 0.2156    | 0.7012        | 892         |

### 结果分析

1. **Insertion Score**: SHAP (0.8123) > Grad-CAM++ (0.7845)
   - SHAP能更快地通过插入重要特征恢复预测置信度

2. **Deletion Score**: SHAP (0.2156) < Grad-CAM++ (0.2341)
   - SHAP识别的重要特征删除后对预测影响更大

3. **Faithfulness**: SHAP (0.7012) > Grad-CAM++ (0.6523)
   - SHAP的解释权重与实际特征重要性相关性更高

4. **Complexity**: SHAP (892) < Grad-CAM++ (1247)
   - SHAP提供更简洁的解释

## 注意事项

1. **计算成本**: Faithfulness指标需要多次前向传播，计算成本较高
2. **样本数量**: 建议至少评估50个样本以获得稳定的统计结果
3. **基线值**: Insertion/Deletion使用0作为基线值，可根据需要调整
4. **阈值设置**: Complexity指标的阈值默认为0.1，可根据实际情况调整

## 引用

如果使用本评估系统，请引用以下论文：

```bibtex
@inproceedings{petsiuk2018rise,
  title={RISE: Randomized input sampling for explanation of black-box models},
  author={Petsiuk, Vitali and Das, Abir and Saenko, Kate},
  booktitle={BMVC},
  year={2018}
}

@article{samek2016evaluating,
  title={Evaluating the visualization of what a deep neural network has learned},
  author={Samek, Wojciech and Binder, Alexander and Montavon, Gr{\'e}goire and Lapuschkin, Sebastian and M{\"u}ller, Klaus-Robert},
  journal={IEEE transactions on neural networks and learning systems},
  year={2016}
}
```

## 常见问题

### Q: 如何适配自己的模型？

A: 修改`run_quantitative_eval.py`中的`load_model`函数，加载你的模型架构。

### Q: 如何处理多模态输入？

A: 使用`MultiModalGradCAM`和`MultiModalSHAPAnalyzer`类，分别处理不同模态。

### Q: 评估时间太长怎么办？

A: 减少`num_samples`或`num_steps`参数，或使用GPU加速。

### Q: 如何添加新的解释方法？

A: 实现生成importance map的方法，然后使用`evaluator.evaluate_method()`进行评估。

## 联系方式

如有问题或建议，请联系项目维护者。
