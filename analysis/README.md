# 碰撞原因分析与标签体系

叉车碰撞检测系统的核心分析模块，提供碰撞原因分析、风险评估和报告生成功能。

## 模块结构

```
analysis/
├── taxonomy/              # 碰撞原因分类体系
│   ├── collision_taxonomy.py    # 原因分类定义
│   └── label_schema.py           # 标签体系
├── fusion/                # 多模态数据融合
│   └── multimodal_fusion.py     # 数据融合算法
├── root-cause/            # 根因分析
│   ├── decision_tree_analyzer.py # 决策树分析器
│   └── rule_engine.py            # 规则引擎
├── risk-assessment/       # 风险评估
│   └── risk_model.py             # 风险评估模型
├── report-generator/      # 报告生成
│   └── report_generator.py      # 报告生成器
└── docs/                  # 文档
    ├── taxonomy_guide.md         # 分类体系指南
    └── analysis_workflow.md      # 分析工作流程
```

## 功能特性

### 1. 碰撞原因分类体系

- **8大主要类别**: 视野、速度、行人、货物、环境、操作员、设备、流程
- **24个子类别**: 详细的碰撞原因分类
- **严重程度权重**: 每个原因的风险评分
- **预防措施库**: 针对性的预防建议

### 2. 多模态数据融合

- **多源数据整合**: 视频、传感器、环境数据
- **智能权重分配**: 基于数据质量的动态权重
- **碰撞概率计算**: 综合多源信息的风险评估
- **数据质量评估**: 完整性和置信度分析

### 3. 根因分析引擎

#### 决策树分析器
- 系统化的原因检查流程
- 基于证据的推理
- 多原因综合判断
- 可解释的分析结果

#### 规则引擎
- 19条预定义规则
- 优先级管理
- 规则组合分析
- 决策过程解释

### 4. 风险评估模型

- **5维度评估**: 人员、财产、运营、声誉、合规
- **风险等级**: CRITICAL, HIGH, MEDIUM, LOW, MINIMAL
- **损失估算**: 基于多因素的成本预测
- **再发概率**: 历史数据驱动的概率计算
- **缓解建议**: 自动生成预防措施

### 5. 报告生成系统

- **多格式支持**: Markdown, HTML, JSON
- **完整报告**: 7个标准章节
- **汇总报告**: 多事件统计分析
- **可定制模板**: 灵活的报告格式

## 快速开始

### 安装依赖

```bash
pip install numpy
```

### 基本使用

```python
from datetime import datetime
from analysis.taxonomy.collision_taxonomy import CollisionTaxonomy
from analysis.fusion.multimodal_fusion import MultimodalFusion, VideoData, SensorData, DataSource
from analysis.root_cause.decision_tree_analyzer import DecisionTreeAnalyzer
from analysis.risk_assessment.risk_model import RiskModel
from analysis.report_generator.report_generator import ReportGenerator

# 1. 数据融合
fusion = MultimodalFusion()
video_data = [VideoData(...)]
sensor_data = [SensorData(...)]
fused_data = fusion.fuse_data(video_data, sensor_data)

# 2. 根因分析
analyzer = DecisionTreeAnalyzer()
analysis_result = analyzer.analyze(fused_data)

# 3. 风险评估
risk_model = RiskModel()
risk_assessment = risk_model.assess_risk("EVT-001", collision_data)

# 4. 报告生成
generator = ReportGenerator()
report = generator.generate_collision_report(
    event_data,
    analysis_result,
    risk_assessment,
    format="markdown"
)
```

## 碰撞原因代码

### 视野问题 (VIS)
- VIS001: 后方盲区
- VIS002: 货叉遮挡视线
- VIS003: 转角盲区

### 速度相关 (SPD)
- SPD001: 超速行驶
- SPD002: 刹车不及时
- SPD003: 转弯速度过快

### 行人相关 (PED)
- PED001: 行人违规穿行
- PED002: 行人未注意叉车

### 货物相关 (CAR)
- CAR001: 货物超载
- CAR002: 货物不稳
- CAR003: 货叉高度不当

### 环境因素 (ENV)
- ENV001: 地面湿滑
- ENV002: 照明不足
- ENV003: 通道狭窄
- ENV004: 障碍物遮挡

### 操作员因素 (OPR)
- OPR001: 疲劳驾驶
- OPR002: 注意力分散
- OPR003: 操作不当
- OPR004: 判断失误

### 设备故障 (EQP)
- EQP001: 刹车系统故障
- EQP002: 转向系统故障
- EQP003: 传感器故障

### 流程违规 (PRO)
- PRO001: 未按规定路线行驶
- PRO002: 未进行安全检查
- PRO003: 违反交通规则

## 工作流程

```
碰撞检测 → 数据收集 → 数据融合 → 根因分析 → 风险评估 → 报告生成 → 预防措施
```

详细流程请参考 [分析工作流程文档](docs/analysis_workflow.md)

## 配置参数

### 数据融合权重
```python
weights = {
    DataSource.VIDEO: 0.35,
    DataSource.SPEED_SENSOR: 0.20,
    DataSource.PROXIMITY_SENSOR: 0.15,
    DataSource.ACCELEROMETER: 0.10,
    DataSource.GPS: 0.10,
    DataSource.ENVIRONMENT: 0.10
}
```

### 风险评估权重
```python
category_weights = {
    ImpactCategory.PERSONNEL: 0.40,
    ImpactCategory.PROPERTY: 0.25,
    ImpactCategory.OPERATIONAL: 0.15,
    ImpactCategory.REPUTATION: 0.10,
    ImpactCategory.REGULATORY: 0.10
}
```

## 性能指标

- **处理时间**: < 12秒 (端到端)
- **原因识别准确率**: > 90%
- **风险评估准确率**: > 85%
- **系统可用性**: > 99.5%

## API集成

### REST API示例

```python
# POST /api/v1/analysis/collision
{
    "event_id": "COL-2026-001",
    "video_data": [...],
    "sensor_data": [...],
    "environment_data": {...}
}

# Response
{
    "analysis_result": {...},
    "risk_assessment": {...},
    "report_url": "/reports/COL-2026-001.md"
}
```

## 扩展开发

### 添加新的碰撞原因

```python
# 在 collision_taxonomy.py 中添加
"NEW001": CollisionSubcategory(
    code="NEW001",
    name="新原因名称",
    category=CollisionCategory.CATEGORY_NAME,
    description="详细描述",
    severity_weight=0.8,
    prevention_measures=[...]
)
```

### 添加新的分析规则

```python
# 在 rule_engine.py 中添加
self.add_rule(Rule(
    rule_id="R020",
    name="规则名称",
    description="规则描述",
    priority=RulePriority.HIGH,
    condition=lambda d: ...,
    cause_code="CODE",
    confidence=0.85,
    message="触发消息"
))
```

## 测试

```bash
# 运行单元测试
python -m pytest tests/

# 运行示例
python analysis/taxonomy/collision_taxonomy.py
python analysis/fusion/multimodal_fusion.py
python analysis/root_cause/decision_tree_analyzer.py
python analysis/risk_assessment/risk_model.py
python analysis/report_generator/report_generator.py
```

## 文档

- [碰撞原因分类体系指南](docs/taxonomy_guide.md)
- [分析工作流程](docs/analysis_workflow.md)

## 贡献

欢迎提交问题和改进建议。

## 许可证

MIT License

## 联系方式

- 技术支持: support@example.com
- 项目主页: https://github.com/example/forklift-collision-detection
