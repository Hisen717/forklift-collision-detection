"""
交互式HTML报告生成器
使用Plotly生成交互式图表
"""
from typing import Dict, List, Optional
import json
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


class InteractiveReportGenerator:
    """交互式报告生成器"""

    def __init__(self):
        self.theme = {
            'template': 'plotly_white',
            'color_sequence': px.colors.qualitative.Set2
        }

    def generate_interactive_html(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict,
        visualizations: Dict[str, str],
        output_path: str
    ) -> str:
        """生成交互式HTML报告"""

        # 生成各类交互式图表
        charts = {
            'cause_chart': self._create_cause_chart(analysis_result),
            'risk_radar': self._create_risk_radar(risk_assessment),
            'timeline': self._create_timeline_chart(event_data),
            'risk_breakdown': self._create_risk_breakdown(risk_assessment)
        }

        # 生成HTML内容
        html_content = self._build_html_template(
            event_data,
            analysis_result,
            risk_assessment,
            charts,
            visualizations
        )

        # 写入文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        return output_path

    def _create_cause_chart(self, analysis_result: Dict) -> str:
        """创建原因分析图表"""
        primary_cause = analysis_result.get('primary_cause_name', 'Unknown')
        primary_conf = analysis_result.get('confidence', 0)

        causes = [(primary_cause, primary_conf)]
        secondary = analysis_result.get('secondary_causes', [])

        for code, conf in secondary[:4]:
            causes.append((code, conf))

        labels = [c[0] for c in causes]
        values = [c[1] * 100 for c in causes]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']

        fig = go.Figure(data=[
            go.Bar(
                x=values,
                y=labels,
                orientation='h',
                marker=dict(
                    color=colors[:len(labels)],
                    line=dict(color='rgba(0,0,0,0.3)', width=1)
                ),
                text=[f'{v:.1f}%' for v in values],
                textposition='auto',
            )
        ])

        fig.update_layout(
            title='碰撞原因分析（置信度）',
            xaxis_title='置信度 (%)',
            yaxis_title='原因',
            template=self.theme['template'],
            height=400,
            margin=dict(l=150, r=50, t=50, b=50)
        )

        return fig.to_html(full_html=False, include_plotlyjs='cdn')

    def _create_risk_radar(self, risk_assessment: Dict) -> str:
        """创建风险雷达图"""
        severity_factors = risk_assessment.get('severity_factors', {})

        if not severity_factors:
            # 默认数据
            severity_factors = {
                'speed': 0.5,
                'proximity': 0.5,
                'load': 0.5,
                'visibility': 0.5,
                'experience': 0.5
            }

        categories = list(severity_factors.keys())
        values = [v * 100 for v in severity_factors.values()]

        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='风险因素',
            line=dict(color='#FF6B6B', width=2),
            fillcolor='rgba(255, 107, 107, 0.3)'
        ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            showlegend=False,
            title='风险因素雷达图',
            template=self.theme['template'],
            height=500
        )

        return fig.to_html(full_html=False, include_plotlyjs='cdn')

    def _create_timeline_chart(self, event_data: Dict) -> str:
        """创建时间线图表"""
        # 模拟时间线数据
        events = [
            {'time': -10, 'event': '叉车启动', 'type': 'normal'},
            {'time': -5, 'event': '检测到行人', 'type': 'warning'},
            {'time': -2, 'event': '距离过近警告', 'type': 'warning'},
            {'time': 0, 'event': '碰撞发生', 'type': 'critical'},
            {'time': 1, 'event': '紧急制动', 'type': 'response'},
            {'time': 5, 'event': '事件记录', 'type': 'normal'}
        ]

        times = [e['time'] for e in events]
        event_names = [e['event'] for e in events]
        colors_map = {
            'normal': '#4ECDC4',
            'warning': '#FFA07A',
            'critical': '#FF6B6B',
            'response': '#45B7D1'
        }
        colors = [colors_map[e['type']] for e in events]

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=times,
            y=[1] * len(times),
            mode='markers+text',
            marker=dict(
                size=[30 if e['type'] == 'critical' else 20 for e in events],
                color=colors,
                line=dict(color='white', width=2)
            ),
            text=event_names,
            textposition='top center',
            textfont=dict(size=10),
            hovertemplate='<b>%{text}</b><br>时间: %{x}秒<extra></extra>'
        ))

        # 添加时间线
        fig.add_trace(go.Scatter(
            x=[min(times), max(times)],
            y=[1, 1],
            mode='lines',
            line=dict(color='gray', width=2),
            showlegend=False,
            hoverinfo='skip'
        ))

        # 添加碰撞时刻标记
        fig.add_vline(x=0, line_dash="dash", line_color="red",
                     annotation_text="碰撞时刻")

        fig.update_layout(
            title='事件时间线',
            xaxis_title='时间 (秒)',
            yaxis=dict(visible=False),
            template=self.theme['template'],
            height=300,
            showlegend=False,
            margin=dict(t=100, b=50)
        )

        return fig.to_html(full_html=False, include_plotlyjs='cdn')

    def _create_risk_breakdown(self, risk_assessment: Dict) -> str:
        """创建风险分解图"""
        risk_scores = risk_assessment.get('risk_scores', [])

        if not risk_scores:
            # 默认数据
            risk_scores = [
                {'category': '人员安全', 'score': 85, 'weight': 0.4},
                {'category': '财产损失', 'score': 70, 'weight': 0.25},
                {'category': '运营影响', 'score': 60, 'weight': 0.2},
                {'category': '合规风险', 'score': 50, 'weight': 0.15}
            ]

        categories = [s['category'] for s in risk_scores]
        scores = [s['score'] for s in risk_scores]
        weights = [s['weight'] * 100 for s in risk_scores]

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('风险评分', '权重分布'),
            specs=[[{'type': 'bar'}, {'type': 'pie'}]]
        )

        # 风险评分条形图
        fig.add_trace(
            go.Bar(
                x=categories,
                y=scores,
                marker_color='#FF6B6B',
                text=[f'{s}分' for s in scores],
                textposition='auto',
                name='评分'
            ),
            row=1, col=1
        )

        # 权重饼图
        fig.add_trace(
            go.Pie(
                labels=categories,
                values=weights,
                marker=dict(colors=px.colors.qualitative.Set2),
                textinfo='label+percent',
                name='权重'
            ),
            row=1, col=2
        )

        fig.update_layout(
            title_text='风险评估详细分解',
            template=self.theme['template'],
            height=400,
            showlegend=False
        )

        return fig.to_html(full_html=False, include_plotlyjs='cdn')

    def _build_html_template(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict,
        charts: Dict[str, str],
        visualizations: Dict[str, str]
    ) -> str:
        """构建HTML模板"""

        # 提取关键信息
        event_id = event_data.get('event_id', 'N/A')
        timestamp = event_data.get('timestamp', 'N/A')
        location = event_data.get('location', 'N/A')
        primary_cause = analysis_result.get('primary_cause_name', 'N/A')
        confidence = analysis_result.get('confidence', 0)
        risk_level = risk_assessment.get('overall_risk_level', 'N/A')
        risk_score = risk_assessment.get('overall_risk_score', 0)

        # 风险等级颜色
        risk_colors = {
            'LOW': '#4ECDC4',
            'MEDIUM': '#FFA07A',
            'HIGH': '#FF6B6B',
            'CRITICAL': '#8B0000'
        }
        risk_color = risk_colors.get(risk_level, '#999')

        html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>叉车碰撞分析报告 - {event_id}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
        }}

        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}

        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}

        .header .meta {{
            font-size: 1.1em;
            opacity: 0.9;
        }}

        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            padding: 40px;
            background: #f8f9fa;
        }}

        .summary-card {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }}

        .summary-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 5px 20px rgba(0,0,0,0.15);
        }}

        .summary-card h3 {{
            color: #666;
            font-size: 0.9em;
            text-transform: uppercase;
            margin-bottom: 10px;
            letter-spacing: 1px;
        }}

        .summary-card .value {{
            font-size: 2em;
            font-weight: bold;
            color: #333;
        }}

        .risk-badge {{
            display: inline-block;
            padding: 8px 20px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 1.2em;
            background: {risk_color};
            color: white;
        }}

        .content {{
            padding: 40px;
        }}

        .section {{
            margin-bottom: 50px;
        }}

        .section h2 {{
            font-size: 1.8em;
            color: #667eea;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
        }}

        .chart-container {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }}

        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}

        .info-item {{
            padding: 15px;
            background: #f8f9fa;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }}

        .info-item strong {{
            color: #667eea;
            display: block;
            margin-bottom: 5px;
        }}

        .recommendations {{
            background: #fff3cd;
            border-left: 5px solid #ffc107;
            padding: 20px;
            border-radius: 5px;
            margin-top: 20px;
        }}

        .recommendations h3 {{
            color: #856404;
            margin-bottom: 15px;
        }}

        .recommendations ul {{
            list-style-position: inside;
            color: #856404;
        }}

        .recommendations li {{
            margin-bottom: 10px;
            line-height: 1.6;
        }}

        .footer {{
            background: #2c3e50;
            color: white;
            padding: 30px;
            text-align: center;
        }}

        .visualization-img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}

        .tabs {{
            display: flex;
            border-bottom: 2px solid #ddd;
            margin-bottom: 20px;
        }}

        .tab {{
            padding: 15px 30px;
            cursor: pointer;
            background: #f8f9fa;
            border: none;
            font-size: 1em;
            transition: all 0.3s;
        }}

        .tab:hover {{
            background: #e9ecef;
        }}

        .tab.active {{
            background: #667eea;
            color: white;
        }}

        .tab-content {{
            display: none;
        }}

        .tab-content.active {{
            display: block;
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <h1>🚨 叉车碰撞事件分析报告</h1>
            <div class="meta">
                <p>事件ID: {event_id} | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
        </div>

        <!-- Summary Cards -->
        <div class="summary">
            <div class="summary-card">
                <h3>事件时间</h3>
                <div class="value">{timestamp}</div>
            </div>
            <div class="summary-card">
                <h3>事件地点</h3>
                <div class="value">{location}</div>
            </div>
            <div class="summary-card">
                <h3>主要原因</h3>
                <div class="value" style="font-size: 1.3em;">{primary_cause}</div>
                <p style="margin-top: 10px; color: #666;">置信度: {confidence:.0%}</p>
            </div>
            <div class="summary-card">
                <h3>风险等级</h3>
                <div class="value">
                    <span class="risk-badge">{risk_level}</span>
                </div>
                <p style="margin-top: 10px; color: #666;">评分: {risk_score:.1f}/100</p>
            </div>
        </div>

        <!-- Main Content -->
        <div class="content">
            <!-- Event Details -->
            <div class="section">
                <h2>📋 事件详情</h2>
                <div class="info-grid">
                    <div class="info-item">
                        <strong>叉车ID</strong>
                        {event_data.get('forklift_id', 'N/A')}
                    </div>
                    <div class="info-item">
                        <strong>行驶速度</strong>
                        {event_data.get('speed', 'N/A')} km/h
                    </div>
                    <div class="info-item">
                        <strong>载重</strong>
                        {event_data.get('load_weight', 'N/A')} kg
                    </div>
                    <div class="info-item">
                        <strong>操作员经验</strong>
                        {event_data.get('operator_experience', 'N/A')} 年
                    </div>
                    <div class="info-item">
                        <strong>碰撞类型</strong>
                        {event_data.get('impact_type', 'N/A')}
                    </div>
                    <div class="info-item">
                        <strong>严重程度</strong>
                        {event_data.get('severity', 'N/A')}
                    </div>
                </div>
            </div>

            <!-- Analysis Charts -->
            <div class="section">
                <h2>📊 分析图表</h2>

                <div class="tabs">
                    <button class="tab active" onclick="showTab('cause')">原因分析</button>
                    <button class="tab" onclick="showTab('risk')">风险评估</button>
                    <button class="tab" onclick="showTab('timeline')">时间线</button>
                    <button class="tab" onclick="showTab('breakdown')">风险分解</button>
                </div>

                <div id="cause" class="tab-content active">
                    <div class="chart-container">
                        {charts['cause_chart']}
                    </div>
                </div>

                <div id="risk" class="tab-content">
                    <div class="chart-container">
                        {charts['risk_radar']}
                    </div>
                </div>

                <div id="timeline" class="tab-content">
                    <div class="chart-container">
                        {charts['timeline']}
                    </div>
                </div>

                <div id="breakdown" class="tab-content">
                    <div class="chart-container">
                        {charts['risk_breakdown']}
                    </div>
                </div>
            </div>

            <!-- Recommendations -->
            <div class="section">
                <h2>💡 建议措施</h2>
                <div class="recommendations">
                    <h3>立即行动</h3>
                    <ul>
                        {''.join([f'<li>{rec}</li>' for rec in risk_assessment.get('recommendations', ['暂无建议'])[:5]])}
                    </ul>
                </div>
            </div>
        </div>

        <!-- Footer -->
        <div class="footer">
            <p>© 2026 叉车碰撞检测系统 | 报告版本 1.0</p>
            <p style="margin-top: 10px; opacity: 0.8;">本报告由AI系统自动生成，仅供参考</p>
        </div>
    </div>

    <script>
        function showTab(tabName) {{
            // Hide all tabs
            const contents = document.querySelectorAll('.tab-content');
            contents.forEach(content => content.classList.remove('active'));

            const tabs = document.querySelectorAll('.tab');
            tabs.forEach(tab => tab.classList.remove('active'));

            // Show selected tab
            document.getElementById(tabName).classList.add('active');
            event.target.classList.add('active');
        }}
    </script>
</body>
</html>
"""
        return html
