# Explainability Module (XAI)

可解释AI模块，为叉车碰撞检测系统提供决策解释和可视化功能。

## 功能特性

### 1. Grad-CAM++ 视觉注意力热图
- 生成类激活映射，显示模型关注的区域
- 支持2D和3D卷积网络
- 支持多模态模型（视频+传感器）
- 时序热图生成

### 2. SHAP 特征重要性分析
- 计算每个特征对预测的贡献度
- 支持表格数据和深度学习模型
- 多模态特征重要性分析
- 正负贡献分离

### 3. 时序注意力可视化
- 显示模型在时间维度上的关注点
- 识别关键帧
- 注意力分布统计分析
- 时序热图生成

### 4. 决策路径追踪
- 记录模型推理过程中的每一步
- 可视化决策流程图
- 识别关键决策节点
- 导出决策路径为JSON

### 5. 自然语言解释
- 生成人类可读的解释文本
- 支持中英文
- 风险评估和建议
- 场景对比解释

### 6. 综合可视化
- 将所有解释组件整合到一个界面
- 视频级别的解释生成
- 多场景对比可视化
- 交互式解释界面

## 安装依赖

```bash
pip install torch torchvision
pip install opencv-python
pip install matplotlib
pip install numpy
pip install shap  # 可选，用于SHAP分析
```

## 快速开始

### 基本使用

```python
from analysis.explainability import create_explainability_api
import torch

# 加载模型
model = load_your_model()

# 定义特征名称
feature_names = ['speed', 'distance', 'acceleration', 'lighting', 'floor_condition']

# 创建API
api = create_explainability_api(
    model=model,
    feature_names=feature_names,
    config={'language': 'zh'}
)

# 生成单帧解释
result = api.explain_single_prediction(
    video_input=video_tensor,
    sensor_input=sensor_tensor,
    frame=frame_image,
    sensor_values=sensor_dict,
    generate_visualization=True
)

# 查看结果
print(f"预测: {result['prediction']:.2%}")
print(f"解释: {result['explanation'].summary}")
print(f"关键帧: {result['key_frames']}")
```

### 视频级别解释

```python
# 为整个视频生成解释
api.explain_video_sequence(
    video_path='input.mp4',
    output_path='output_with_explanations.mp4',
    sensor_data=sensor_data_list,
    fps=30
)
```

### 场景对比

```python
# 对比多个场景
scenarios = [
    {'video_input': video1, 'frame': frame1, 'label': '正常驾驶'},
    {'video_input': video2, 'frame': frame2, 'label': '高速行驶'},
    {'video_input': video3, 'frame': frame3, 'label': '障碍物接近'}
]

comparison = api.compare_scenarios(
    scenarios,
    output_path='comparison.png'
)
```

## 模块详解

### Grad-CAM++

```python
from analysis.explainability import GradCAMPlusPlus

# 创建Grad-CAM
gradcam = GradCAMPlusPlus(model, target_layer)

# 生成热图
heatmap = gradcam.generate_heatmap(input_tensor, target_class=1)

# 生成时序热图
temporal_heatmaps = gradcam.generate_temporal_heatmaps(input_tensor)
```

### SHAP分析

```python
from analysis.explainability import SHAPAnalyzer

# 创建分析器
shap_analyzer = SHAPAnalyzer(
    model=model,
    feature_names=feature_names,
    background_data=background_samples
)

# 分析特征重要性
importances = shap_analyzer.analyze_features(input_data, feature_values)

# 获取Top-K特征
top_features = shap_analyzer.get_top_features(input_data, top_k=5)
```

### 时序注意力

```python
from analysis.explainability import TemporalAttentionVisualizer

# 创建可视化器
temporal_viz = TemporalAttentionVisualizer(model, attention_layer)

# 提取注意力权重
attention = temporal_viz.extract_temporal_attention(input_tensor)

# 可视化
fig = temporal_viz.visualize_temporal_attention(
    input_tensor,
    save_path='temporal_attention.png'
)

# 获取关键帧
key_frames = temporal_viz.get_key_frames(input_tensor, top_k=3)
```

### 决策路径追踪

```python
from analysis.explainability import DecisionPathTracker

# 创建追踪器
tracker = DecisionPathTracker(model)

# 追踪推理过程
output = tracker.track_inference(input_tensor)

# 获取摘要
summary = tracker.summarize_path()

# 导出和可视化
tracker.export_to_json('decision_path.json')
tracker.visualize_path('decision_path.png')
```

### 自然语言解释

```python
from analysis.explainability import NaturalLanguageExplainer

# 创建解释器
explainer = NaturalLanguageExplainer(language='zh')

# 生成解释
explanation = explainer.explain_prediction(
    prediction=0.85,
    feature_importances=feature_list,
    attention_info=attention_dict,
    sensor_data=sensor_dict,
    temporal_info=temporal_dict
)

print(explanation.summary)
print(explanation.detailed_explanation)
print(explanation.recommendations)
```

## 输出示例

### 解释文本示例（中文）

```
检测到严重碰撞风险，置信度85%。
关键因素：速度（重要性：35%）
关键因素：距离（重要性：28%）
视觉系统主要关注前方中心区域，检测到行人、障碍物。
传感器数据显示：速度22.5km/h、距离1.2米、加速度-3.5m/s²。
在2.3秒时刻检测到异常行为。

风险评估：极高风险，需要立即采取行动。碰撞可能在数秒内发生。

建议：
- 立即停车或减速
- 鸣笛警告周围人员
- 增加与障碍物的距离
```

### 解释文本示例（英文）

```
Detected severe collision risk with 85% confidence.
Key factor: speed (importance: 35%)
Key factor: distance (importance: 28%)
Visual system focuses on center area, detecting person, obstacle.
Sensor data shows: speed 22.5km/h, distance 1.2m, acceleration -3.5m/s².
Abnormal behavior detected at 2.3 seconds.

Risk Assessment: Critical risk, immediate action required. Collision may occur within seconds.

Recommendations:
- Stop or decelerate immediately
- Sound horn to warn nearby personnel
- Increase distance from obstacles
```

## API参考

### ExplainabilityAPI

主要API类，提供统一接口。

**方法：**

- `explain_single_prediction()`: 解释单个预测
- `explain_video_sequence()`: 解释视频序列
- `compare_scenarios()`: 对比多个场景
- `initialize_shap()`: 初始化SHAP分析器
- `export_decision_path()`: 导出决策路径
- `visualize_decision_path()`: 可视化决策路径

### 配置选项

```python
config = {
    'target_layer': model.conv_layer,  # Grad-CAM目标层
    'attention_layer': model.attention,  # 注意力层
    'language': 'zh',  # 语言 ('zh' 或 'en')
    'background_data': background_samples,  # SHAP背景数据
    'num_background_samples': 100  # 背景样本数量
}
```

## 性能优化

1. **Grad-CAM**: 使用较低分辨率的输入可以加速计算
2. **SHAP**: 减少背景样本数量可以加速，但会降低准确性
3. **视频处理**: 可以跳帧处理以提高速度
4. **批处理**: 支持批量处理多个样本

## 注意事项

1. SHAP分析需要安装`shap`库
2. 视频处理需要足够的内存
3. 某些功能需要模型具有特定结构（如注意力层）
4. 建议在GPU上运行以获得更好的性能

## 示例代码

完整示例请参考 `examples.py` 文件。

## 技术细节

### Grad-CAM++算法

Grad-CAM++是Grad-CAM的改进版本，提供更好的定位能力：

1. 计算目标类别相对于特征图的梯度
2. 使用二阶和三阶导数计算权重
3. 加权求和生成热图
4. 应用ReLU和归一化

### SHAP值计算

SHAP基于博弈论的Shapley值：

1. 计算每个特征的边际贡献
2. 考虑所有可能的特征组合
3. 使用KernelExplainer或DeepExplainer
4. 生成特征重要性排序

### 时序注意力

提取和可视化时序模型的注意力权重：

1. 从注意力层提取权重
2. 平均多头注意力
3. 归一化到[0,1]
4. 识别峰值帧

## 贡献

欢迎提交问题和改进建议！

## 许可证

MIT License
