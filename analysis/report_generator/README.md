# 分析报告生成系统

完整的碰撞分析报告生成系统，支持多格式导出、可视化、视频标注和自然语言生成。

## 功能特性

### 1. 多格式报告导出
- **Markdown**: 纯文本格式，易于版本控制
- **HTML**: 简单网页格式
- **JSON**: 结构化数据格式
- **PDF**: 专业打印格式（使用reportlab）
- **交互式HTML**: 带Plotly图表的交互式报告

### 2. 可视化图表
- 轨迹图：显示叉车和行人的运动轨迹
- 热图：碰撞风险区域热力图
- 时序图：碰撞前后事件时间线
- 原因分布图：饼图和条形图展示原因分析
- 风险雷达图：多维度风险因素评估

### 3. 视频标注
- 检测框标注（叉车、行人、障碍物）
- 轨迹可视化
- 热图叠加
- 碰撞时刻高亮
- 信息面板显示
- 对比视频生成（原始+标注）

### 4. 自然语言生成
- 基于模板的叙述生成
- 自动生成事件描述
- 原因分析解释
- 风险评估说明
- 建议措施描述

### 5. 报告模板系统
- 支持自定义模板（Jinja2）
- 默认Markdown和HTML模板
- 灵活的上下文变量
- 模板管理功能

## 模块结构

```
report-generator/
├── report_generator.py      # 主报告生成器
├── visualization.py          # 可视化模块
├── nlg_generator.py         # 自然语言生成
├── video_annotator.py       # 视频标注
├── interactive_report.py    # 交互式HTML报告
├── pdf_generator.py         # PDF报告生成
├── template_manager.py      # 模板管理
└── templates/               # 报告模板目录
```

## 使用示例

### 基本使用

```python
from report_generator import ReportGenerator

# 初始化生成器
generator = ReportGenerator()

# 准备数据
event_data = {
    "event_id": "COL-2026-001",
    "timestamp": "2026-03-09 14:30:00",
    "location": "仓库A-通道3",
    "forklift_id": "FL-001",
    "speed": 18.5,
    "load_weight": 2200,
    # ... 更多字段
}

analysis_result = {
    "primary_cause_name": "超速行驶",
    "confidence": 0.9,
    "secondary_causes": [("PED001", 0.85)],
    "reasoning": ["检测到超速行驶", "行人距离过近"]
}

risk_assessment = {
    "overall_risk_level": "HIGH",
    "overall_risk_score": 75.5,
    "recommendations": ["立即停止作业", "加强速度管理"]
}

# 生成Markdown报告
markdown_report = generator.generate_collision_report(
    event_data,
    analysis_result,
    risk_assessment,
    format="markdown"
)

print(markdown_report)
```

### 生成完整报告（含可视化）

```python
# 生成PDF报告（含可视化图表）
pdf_path = generator.generate_collision_report(
    event_data,
    analysis_result,
    risk_assessment,
    format="pdf",
    output_dir="./reports/COL-2026-001",
    include_visualizations=True
)

print(f"PDF报告已生成: {pdf_path}")
```

### 生成交互式HTML报告

```python
# 生成交互式HTML报告（Plotly图表）
html_path = generator.generate_collision_report(
    event_data,
    analysis_result,
    risk_assessment,
    format="interactive",
    output_dir="./reports/COL-2026-001",
    include_visualizations=True
)

print(f"交互式报告已生成: {html_path}")
```

### 视频标注

```python
# 生成带标注的视频
detections = [
    {
        "frame": 0,
        "object_id": "forklift_1",
        "type": "forklift",
        "bbox": [100, 100, 200, 200],
        "confidence": 0.95
    },
    # ... 更多检测结果
]

video_path = generator.generate_collision_report(
    event_data,
    analysis_result,
    risk_assessment,
    format="markdown",
    output_dir="./reports/COL-2026-001",
    include_video=True,
    video_path="./videos/collision_001.mp4",
    detections=detections
)
```

### 自然语言叙述

```python
# 生成自然语言报告
narrative = generator.generate_natural_language_report(
    event_data,
    analysis_result,
    risk_assessment
)

print(narrative)
```

### 使用自定义模板

```python
from template_manager import ReportTemplateManager

# 初始化模板管理器
template_mgr = ReportTemplateManager()

# 创建自定义模板
custom_template = """
# {{ title }}
事件: {{ event_id }}
原因: {{ primary_cause }}
风险: {{ risk_level }}
"""

template_mgr.create_custom_template('custom.md', custom_template)

# 准备上下文
context = template_mgr.prepare_context(
    event_data,
    analysis_result,
    risk_assessment
)

# 渲染模板
report = template_mgr.render_template('custom.md', context)
print(report)
```

## 数据格式

### event_data 字段

```python
{
    "event_id": str,              # 事件ID
    "timestamp": str,             # 时间戳
    "location": str,              # 地点
    "location_type": str,         # 位置类型
    "impact_type": str,           # 碰撞类型
    "severity": str,              # 严重程度
    "forklift_id": str,           # 叉车ID
    "speed": float,               # 速度 (km/h)
    "load_weight": float,         # 载重 (kg)
    "fork_height": float,         # 货叉高度 (m)
    "operator_id": str,           # 操作员ID
    "operator_experience": int,   # 经验 (年)
    "operator_shift_hours": float,# 当班时长 (小时)
    "injury_count": int,          # 受伤人数
    "collision_frame": int,       # 碰撞帧号
    "trajectory_data": List[Dict],# 轨迹数据
    "collision_zones": List[Dict],# 碰撞区域
    "timeline_events": List[Dict] # 时间线事件
}
```

### analysis_result 字段

```python
{
    "primary_cause_code": str,    # 主要原因代码
    "primary_cause_name": str,    # 主要原因名称
    "confidence": float,          # 置信度 (0-1)
    "secondary_causes": List[Tuple[str, float]], # 次要原因
    "reasoning": List[str],       # 推理过程
    "evidence": Dict              # 证据数据
}
```

### risk_assessment 字段

```python
{
    "overall_risk_level": str,    # 风险等级 (LOW/MEDIUM/HIGH/CRITICAL)
    "overall_risk_score": float,  # 风险评分 (0-100)
    "mitigation_priority": str,   # 缓解优先级
    "estimated_cost": float,      # 预估损失
    "probability_of_recurrence": float, # 再次发生概率
    "risk_scores": List[Dict],    # 各类别风险评分
    "severity_factors": Dict[str, float], # 严重程度因素
    "recommendations": List[str]  # 建议措施
}
```

## 依赖项

```
matplotlib>=3.5.0
plotly>=5.0.0
opencv-python>=4.5.0
reportlab>=3.6.0
jinja2>=3.0.0
scipy>=1.7.0
numpy>=1.21.0
```

## 安装

```bash
pip install matplotlib plotly opencv-python reportlab jinja2 scipy numpy
```

## 注意事项

1. **中文字体**: matplotlib需要配置中文字体（SimHei或其他）
2. **视频编解码**: 需要系统支持mp4v编解码器
3. **PDF生成**: reportlab默认不支持中文，需要配置字体
4. **内存使用**: 处理大视频时注意内存占用
5. **文件权限**: 确保输出目录有写入权限

## 扩展开发

### 添加新的可视化类型

在 `visualization.py` 中添加新方法：

```python
def generate_custom_chart(self, data, output_path):
    # 实现自定义图表
    pass
```

### 添加新的报告格式

在 `report_generator.py` 中添加：

```python
def _generate_custom_report(self, event_data, analysis_result, risk_assessment):
    # 实现自定义格式
    pass
```

### 自定义NLG模板

在 `nlg_generator.py` 中修改模板：

```python
self.templates['custom_template'] = [
    "模板文本 {variable}",
    # 更多变体
]
```

## 性能优化

- 使用缓存避免重复生成可视化
- 异步处理视频标注
- 批量生成多个报告
- 压缩输出文件

## 许可证

MIT License
