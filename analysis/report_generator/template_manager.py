"""
报告模板系统
支持自定义报告模板
"""
from typing import Dict, List, Optional
from jinja2 import Template, Environment, FileSystemLoader
import os
from pathlib import Path


class ReportTemplateManager:
    """报告模板管理器"""

    def __init__(self, template_dir: Optional[str] = None):
        if template_dir is None:
            template_dir = os.path.join(
                os.path.dirname(__file__),
                'templates'
            )

        self.template_dir = template_dir
        Path(template_dir).mkdir(parents=True, exist_ok=True)

        self.env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=True
        )

        # 创建默认模板
        self._create_default_templates()

    def _create_default_templates(self):
        """创建默认模板"""
        # Markdown模板
        markdown_template = """# {{ title }}

**事件ID**: {{ event_id }}
**生成时间**: {{ generated_at }}
**报告版本**: {{ version }}

---

## 执行摘要

{{ executive_summary }}

## 事件详情

**时间**: {{ event_time }}
**地点**: {{ event_location }}
**严重程度**: {{ severity }}

### 叉车信息
- **叉车ID**: {{ forklift_id }}
- **速度**: {{ speed }} km/h
- **载重**: {{ load }} kg

### 操作员信息
- **操作员ID**: {{ operator_id }}
- **经验**: {{ experience }} 年
- **当班时长**: {{ shift_hours }} 小时

## 根因分析

**主要原因**: {{ primary_cause }} (置信度: {{ confidence }})

{% if secondary_causes %}
**次要原因**:
{% for cause, conf in secondary_causes %}
- {{ cause }}: {{ conf }}
{% endfor %}
{% endif %}

{% if reasoning %}
**分析推理**:
{% for reason in reasoning %}
{{ loop.index }}. {{ reason }}
{% endfor %}
{% endif %}

## 风险评估

**风险等级**: {{ risk_level }}
**风险评分**: {{ risk_score }}/100
**再次发生概率**: {{ recurrence_prob }}

## 建议措施

{% for rec in recommendations %}
{{ loop.index }}. {{ rec }}
{% endfor %}

---

*报告生成时间: {{ generated_at }}*
"""

        # HTML模板
        html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>{{ title }}</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .section {
            background: white;
            padding: 20px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .section h2 {
            color: #667eea;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }
        .risk-badge {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 15px;
            font-weight: bold;
            background: {{ risk_color }};
            color: white;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border: 1px solid #ddd;
        }
        th {
            background: #667eea;
            color: white;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>{{ title }}</h1>
        <p>事件ID: {{ event_id }} | 生成时间: {{ generated_at }}</p>
    </div>

    <div class="section">
        <h2>执行摘要</h2>
        <p>{{ executive_summary }}</p>
        <p><strong>风险等级:</strong> <span class="risk-badge">{{ risk_level }}</span></p>
    </div>

    <div class="section">
        <h2>事件详情</h2>
        <table>
            <tr><th>项目</th><th>内容</th></tr>
            <tr><td>事件时间</td><td>{{ event_time }}</td></tr>
            <tr><td>事件地点</td><td>{{ event_location }}</td></tr>
            <tr><td>叉车ID</td><td>{{ forklift_id }}</td></tr>
            <tr><td>速度</td><td>{{ speed }} km/h</td></tr>
            <tr><td>载重</td><td>{{ load }} kg</td></tr>
        </table>
    </div>

    <div class="section">
        <h2>根因分析</h2>
        <p><strong>主要原因:</strong> {{ primary_cause }} (置信度: {{ confidence }})</p>
        {% if reasoning %}
        <h3>分析推理:</h3>
        <ol>
        {% for reason in reasoning %}
            <li>{{ reason }}</li>
        {% endfor %}
        </ol>
        {% endif %}
    </div>

    <div class="section">
        <h2>建议措施</h2>
        <ol>
        {% for rec in recommendations %}
            <li>{{ rec }}</li>
        {% endfor %}
        </ol>
    </div>
</body>
</html>
"""

        # 保存模板
        self._save_template('default_markdown.md', markdown_template)
        self._save_template('default_html.html', html_template)

    def _save_template(self, filename: str, content: str):
        """保存模板"""
        path = os.path.join(self.template_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)

    def render_template(
        self,
        template_name: str,
        context: Dict
    ) -> str:
        """渲染模板"""
        template = self.env.get_template(template_name)
        return template.render(**context)

    def create_custom_template(
        self,
        name: str,
        content: str
    ):
        """创建自定义模板"""
        self._save_template(name, content)

    def list_templates(self) -> List[str]:
        """列出所有模板"""
        return [f for f in os.listdir(self.template_dir)
                if f.endswith(('.md', '.html', '.txt'))]

    def prepare_context(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> Dict:
        """准备模板上下文"""
        from datetime import datetime

        # 风险等级颜色映射
        risk_colors = {
            'LOW': '#4ECDC4',
            'MEDIUM': '#FFA07A',
            'HIGH': '#FF6B6B',
            'CRITICAL': '#8B0000'
        }

        context = {
            # 基本信息
            'title': '叉车碰撞事件分析报告',
            'event_id': event_data.get('event_id', 'N/A'),
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'version': '2.0',

            # 事件信息
            'event_time': event_data.get('timestamp', 'N/A'),
            'event_location': event_data.get('location', 'N/A'),
            'severity': event_data.get('severity', 'N/A'),

            # 叉车信息
            'forklift_id': event_data.get('forklift_id', 'N/A'),
            'speed': event_data.get('speed', 'N/A'),
            'load': event_data.get('load_weight', 'N/A'),

            # 操作员信息
            'operator_id': event_data.get('operator_id', 'N/A'),
            'experience': event_data.get('operator_experience', 'N/A'),
            'shift_hours': event_data.get('operator_shift_hours', 'N/A'),

            # 分析结果
            'primary_cause': analysis_result.get('primary_cause_name', 'N/A'),
            'confidence': f"{analysis_result.get('confidence', 0):.0%}",
            'secondary_causes': analysis_result.get('secondary_causes', []),
            'reasoning': analysis_result.get('reasoning', []),

            # 风险评估
            'risk_level': risk_assessment.get('overall_risk_level', 'N/A'),
            'risk_score': f"{risk_assessment.get('overall_risk_score', 0):.1f}",
            'risk_color': risk_colors.get(
                risk_assessment.get('overall_risk_level', 'LOW'),
                '#999'
            ),
            'recurrence_prob': f"{risk_assessment.get('probability_of_recurrence', 0):.0%}",
            'recommendations': risk_assessment.get('recommendations', []),

            # 执行摘要
            'executive_summary': self._generate_summary(
                event_data, analysis_result, risk_assessment
            )
        }

        return context

    def _generate_summary(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成执行摘要"""
        summary_parts = []

        timestamp = event_data.get('timestamp', 'N/A')
        location = event_data.get('location', 'N/A')
        primary_cause = analysis_result.get('primary_cause_name', 'N/A')
        risk_level = risk_assessment.get('overall_risk_level', 'N/A')

        summary_parts.append(
            f"在{timestamp}，{location}发生叉车碰撞事件。"
        )
        summary_parts.append(
            f"经分析，主要原因为{primary_cause}，风险等级为{risk_level}。"
        )

        injury_count = event_data.get('injury_count', 0)
        if injury_count > 0:
            summary_parts.append(f"事件造成{injury_count}人受伤。")

        return " ".join(summary_parts)
