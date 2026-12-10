"""
安全报告自动生成器
生成碰撞分析报告 - 完整版
支持多格式导出、可视化、视频标注、自然语言生成
"""
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass
import json
import sys
import os
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入新模块
from .visualization import CollisionVisualizer
from .nlg_generator import NLGGenerator
from .video_annotator import VideoAnnotator
from .interactive_report import InteractiveReportGenerator
from .pdf_generator import PDFReportGenerator


@dataclass
class ReportSection:
    """报告章节"""
    title: str
    content: str
    subsections: List['ReportSection'] = None


class ReportGenerator:
    """报告生成器 - 完整版"""

    def __init__(self):
        self.report_version = "2.0"
        self.visualizer = CollisionVisualizer()
        self.nlg = NLGGenerator()
        self.video_annotator = VideoAnnotator()
        self.interactive_gen = InteractiveReportGenerator()
        self.pdf_gen = PDFReportGenerator()

    def generate_collision_report(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict,
        format: str = "markdown",
        output_dir: Optional[str] = None,
        include_visualizations: bool = True,
        include_video: bool = False,
        video_path: Optional[str] = None,
        detections: Optional[List[Dict]] = None
    ) -> str:
        """
        生成碰撞分析报告（完整版）

        Args:
            event_data: 事件数据
            analysis_result: 分析结果
            risk_assessment: 风险评估
            format: 输出格式 (markdown/html/json/pdf/interactive)
            output_dir: 输出目录
            include_visualizations: 是否包含可视化
            include_video: 是否生成视频标注
            video_path: 原始视频路径
            detections: 检测结果（用于视频标注）

        Returns:
            报告文件路径或内容
        """

        # 创建输出目录
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        # 生成可视化
        visualizations = {}
        if include_visualizations and output_dir:
            visualizations = self._generate_all_visualizations(
                event_data, analysis_result, risk_assessment, output_dir
            )

        # 生成视频标注
        annotated_video = None
        if include_video and video_path and detections and output_dir:
            annotated_video = self._annotate_video(
                video_path, detections, event_data, output_dir
            )

        # 根据格式生成报告
        if format == "markdown":
            return self._generate_markdown_report(
                event_data,
                analysis_result,
                risk_assessment
            )
        elif format == "html":
            return self._generate_html_report(
                event_data,
                analysis_result,
                risk_assessment
            )
        elif format == "json":
            return self._generate_json_report(
                event_data,
                analysis_result,
                risk_assessment
            )
        elif format == "pdf":
            if not output_dir:
                raise ValueError("PDF格式需要指定output_dir")
            output_path = os.path.join(output_dir, f"report_{event_data.get('event_id', 'unknown')}.pdf")
            return self.pdf_gen.generate_pdf_report(
                event_data,
                analysis_result,
                risk_assessment,
                output_path,
                visualizations
            )
        elif format == "interactive":
            if not output_dir:
                raise ValueError("交互式HTML格式需要指定output_dir")
            output_path = os.path.join(output_dir, f"report_{event_data.get('event_id', 'unknown')}_interactive.html")
            return self.interactive_gen.generate_interactive_html(
                event_data,
                analysis_result,
                risk_assessment,
                visualizations,
                output_path
            )
        else:
            raise ValueError(f"不支持的格式: {format}")

    def _generate_all_visualizations(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict,
        output_dir: str
    ) -> Dict[str, str]:
        """生成所有可视化图表"""
        visualizations = {}

        # 1. 轨迹图
        trajectory_data = event_data.get('trajectory_data', [])
        collision_point = event_data.get('collision_point', (0, 0))
        if trajectory_data:
            traj_path = os.path.join(output_dir, 'trajectory.png')
            self.visualizer.generate_trajectory_plot(
                trajectory_data, collision_point, traj_path
            )
            visualizations['轨迹图'] = traj_path

        # 2. 热图
        collision_zones = event_data.get('collision_zones', [])
        warehouse_dims = event_data.get('warehouse_dims', (100, 100))
        if collision_zones:
            heatmap_path = os.path.join(output_dir, 'heatmap.png')
            self.visualizer.generate_heatmap(
                collision_zones, warehouse_dims, heatmap_path
            )
            visualizations['热图'] = heatmap_path

        # 3. 时序图
        timeline_events = event_data.get('timeline_events', [])
        collision_time = datetime.now()
        if timeline_events:
            timeline_path = os.path.join(output_dir, 'timeline.png')
            self.visualizer.generate_timeline_chart(
                timeline_events, collision_time, timeline_path
            )
            visualizations['时序图'] = timeline_path

        # 4. 原因分布图
        causes = [(analysis_result.get('primary_cause_name', 'Unknown'),
                  analysis_result.get('confidence', 0))]
        causes.extend(analysis_result.get('secondary_causes', [])[:3])
        cause_path = os.path.join(output_dir, 'cause_distribution.png')
        self.visualizer.generate_cause_distribution(causes, cause_path)
        visualizations['原因分布'] = cause_path

        # 5. 风险雷达图
        risk_factors = risk_assessment.get('severity_factors', {})
        if risk_factors:
            radar_path = os.path.join(output_dir, 'risk_radar.png')
            self.visualizer.generate_risk_radar(risk_factors, radar_path)
            visualizations['风险雷达'] = radar_path

        return visualizations

    def _annotate_video(
        self,
        video_path: str,
        detections: List[Dict],
        event_data: Dict,
        output_dir: str
    ) -> str:
        """标注视频"""
        collision_frame = event_data.get('collision_frame')
        output_path = os.path.join(output_dir, 'annotated_video.mp4')

        return self.video_annotator.annotate_video(
            video_path,
            detections,
            output_path,
            show_trajectory=True,
            show_heatmap=True,
            collision_frame=collision_frame
        )

    def generate_natural_language_report(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成自然语言叙述报告"""
        return self.nlg.generate_collision_narrative(
            event_data,
            analysis_result,
            risk_assessment
        )

    def _generate_markdown_report(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成Markdown格式报告"""

        sections = []

        # 标题和元数据
        sections.append(f"# 叉车碰撞事件分析报告\n")
        sections.append(f"**事件ID**: {event_data.get('event_id', 'N/A')}\n")
        sections.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        sections.append(f"**报告版本**: {self.report_version}\n")
        sections.append("\n---\n")

        # 执行摘要
        sections.append(self._generate_executive_summary(
            event_data,
            analysis_result,
            risk_assessment
        ))

        # 事件概况
        sections.append(self._generate_event_overview(event_data))

        # 根因分析
        sections.append(self._generate_root_cause_analysis(analysis_result))

        # 风险评估
        sections.append(self._generate_risk_assessment_section(risk_assessment))

        # 数据分析
        sections.append(self._generate_data_analysis(event_data))

        # 建议措施
        sections.append(self._generate_recommendations(
            analysis_result,
            risk_assessment
        ))

        # 附录
        sections.append(self._generate_appendix(event_data))

        return "\n".join(sections)

    def _generate_executive_summary(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成执行摘要"""
        summary = ["## 执行摘要\n"]

        # 事件基本信息
        timestamp = event_data.get('timestamp', 'N/A')
        location = event_data.get('location', 'N/A')
        summary.append(f"**事件时间**: {timestamp}\n")
        summary.append(f"**事件地点**: {location}\n")

        # 主要原因
        primary_cause = analysis_result.get('primary_cause_name', 'N/A')
        confidence = analysis_result.get('confidence', 0)
        summary.append(f"**主要原因**: {primary_cause} (置信度: {confidence:.1%})\n")

        # 风险等级
        risk_level = risk_assessment.get('overall_risk_level', 'N/A')
        risk_score = risk_assessment.get('overall_risk_score', 0)
        summary.append(f"**风险等级**: {risk_level} (评分: {risk_score:.1f}/100)\n")

        # 影响
        injury_count = event_data.get('injury_count', 0)
        estimated_cost = risk_assessment.get('estimated_cost', 0)
        summary.append(f"**人员伤害**: {injury_count}人\n")
        summary.append(f"**预估损失**: ¥{estimated_cost:,.0f}\n")

        # 关键发现
        summary.append("\n**关键发现**:\n")
        reasoning = analysis_result.get('reasoning', [])
        for i, reason in enumerate(reasoning[:3], 1):
            summary.append(f"{i}. {reason}\n")

        summary.append("\n")
        return "".join(summary)

    def _generate_event_overview(self, event_data: Dict) -> str:
        """生成事件概况"""
        overview = ["## 事件概况\n"]

        overview.append("### 基本信息\n")
        overview.append(f"- **事件ID**: {event_data.get('event_id', 'N/A')}\n")
        overview.append(f"- **发生时间**: {event_data.get('timestamp', 'N/A')}\n")
        overview.append(f"- **发生地点**: {event_data.get('location', 'N/A')}\n")
        overview.append(f"- **位置类型**: {event_data.get('location_type', 'N/A')}\n")
        overview.append(f"- **碰撞类型**: {event_data.get('impact_type', 'N/A')}\n")
        overview.append(f"- **严重程度**: {event_data.get('severity', 'N/A')}\n")

        overview.append("\n### 叉车信息\n")
        overview.append(f"- **叉车ID**: {event_data.get('forklift_id', 'N/A')}\n")
        overview.append(f"- **行驶速度**: {event_data.get('speed', 'N/A')} km/h\n")
        overview.append(f"- **载重**: {event_data.get('load_weight', 'N/A')} kg\n")
        overview.append(f"- **货叉高度**: {event_data.get('fork_height', 'N/A')} m\n")
        overview.append(f"- **倾斜角度**: {event_data.get('tilt_angle', 'N/A')}°\n")

        overview.append("\n### 操作员信息\n")
        overview.append(f"- **操作员ID**: {event_data.get('operator_id', 'N/A')}\n")
        overview.append(f"- **工作经验**: {event_data.get('operator_experience', 'N/A')}年\n")
        overview.append(f"- **当班时长**: {event_data.get('operator_shift_hours', 'N/A')}小时\n")

        overview.append("\n### 环境条件\n")
        env = event_data.get('environment', {})
        if env:
            overview.append(f"- **天气**: {env.get('weather', 'N/A')}\n")
            overview.append(f"- **照明**: {env.get('lighting_level', 'N/A')} lux\n")
            overview.append(f"- **地面状况**: {env.get('floor_condition', 'N/A')}\n")
            overview.append(f"- **温度**: {env.get('temperature', 'N/A')}°C\n")
        else:
            overview.append("- 无环境数据\n")

        overview.append("\n")
        return "".join(overview)

    def _generate_root_cause_analysis(self, analysis_result: Dict) -> str:
        """生成根因分析"""
        analysis = ["## 根因分析\n"]

        analysis.append("### 主要原因\n")
        analysis.append(f"**原因代码**: {analysis_result.get('primary_cause_code', 'N/A')}\n")
        analysis.append(f"**原因名称**: {analysis_result.get('primary_cause_name', 'N/A')}\n")
        analysis.append(f"**置信度**: {analysis_result.get('confidence', 0):.1%}\n")

        analysis.append("\n### 次要原因\n")
        secondary_causes = analysis_result.get('secondary_causes', [])
        if secondary_causes:
            for code, conf in secondary_causes:
                analysis.append(f"- {code}: {conf:.1%}\n")
        else:
            analysis.append("- 无次要原因\n")

        analysis.append("\n### 分析推理\n")
        reasoning = analysis_result.get('reasoning', [])
        if reasoning:
            for i, reason in enumerate(reasoning, 1):
                analysis.append(f"{i}. {reason}\n")
        else:
            analysis.append("- 无推理信息\n")

        analysis.append("\n### 支持证据\n")
        evidence = analysis_result.get('evidence', {})
        if evidence:
            analysis.append("```json\n")
            analysis.append(json.dumps(evidence, indent=2, ensure_ascii=False))
            analysis.append("\n```\n")
        else:
            analysis.append("- 无证据数据\n")

        analysis.append("\n")
        return "".join(analysis)

    def _generate_risk_assessment_section(self, risk_assessment: Dict) -> str:
        """生成风险评估章节"""
        section = ["## 风险评估\n"]

        section.append("### 总体风险\n")
        section.append(f"- **风险等级**: {risk_assessment.get('overall_risk_level', 'N/A')}\n")
        section.append(f"- **风险评分**: {risk_assessment.get('overall_risk_score', 0):.1f}/100\n")
        section.append(f"- **缓解优先级**: {risk_assessment.get('mitigation_priority', 'N/A')}\n")
        section.append(f"- **预估损失**: ¥{risk_assessment.get('estimated_cost', 0):,.0f}\n")
        section.append(f"- **再次发生概率**: {risk_assessment.get('probability_of_recurrence', 0):.1%}\n")

        section.append("\n### 各类别风险评分\n")
        risk_scores = risk_assessment.get('risk_scores', [])
        if risk_scores:
            section.append("| 类别 | 评分 | 权重 | 描述 |\n")
            section.append("|------|------|------|------|\n")
            for score in risk_scores:
                category = score.get('category', 'N/A')
                score_val = score.get('score', 0)
                weight = score.get('weight', 0)
                desc = score.get('description', 'N/A')
                section.append(f"| {category} | {score_val:.1f} | {weight:.1%} | {desc} |\n")

        section.append("\n### 严重程度因素\n")
        severity_factors = risk_assessment.get('severity_factors', {})
        if severity_factors:
            section.append("| 因素 | 评分 | 进度条 |\n")
            section.append("|------|------|--------|\n")
            for factor, value in severity_factors.items():
                bar = "█" * int(value * 10) + "░" * (10 - int(value * 10))
                section.append(f"| {factor} | {value:.2f} | {bar} |\n")

        section.append("\n")
        return "".join(section)

    def _generate_data_analysis(self, event_data: Dict) -> str:
        """生成数据分析"""
        analysis = ["## 数据分析\n"]

        analysis.append("### 多模态数据融合\n")
        analysis.append(f"- **碰撞概率**: {event_data.get('collision_probability', 0):.1%}\n")
        analysis.append(f"- **数据完整性**: {event_data.get('data_completeness', 0):.1%}\n")
        analysis.append(f"- **融合置信度**: {event_data.get('fusion_confidence', 0):.1%}\n")

        analysis.append("\n### 检测到的对象\n")
        detected_objects = event_data.get('detected_objects', [])
        if detected_objects:
            analysis.append("| 类型 | 距离 | 位置 | 置信度 |\n")
            analysis.append("|------|------|------|--------|\n")
            for obj in detected_objects:
                obj_type = obj.get('type', 'N/A')
                distance = obj.get('distance', 'N/A')
                position = obj.get('position', 'N/A')
                confidence = obj.get('confidence', 'N/A')
                analysis.append(f"| {obj_type} | {distance} | {position} | {confidence} |\n")
        else:
            analysis.append("- 无检测对象\n")

        analysis.append("\n### 贡献因素\n")
        contributing_factors = event_data.get('contributing_factors', [])
        if contributing_factors:
            for factor in contributing_factors:
                analysis.append(f"- {factor}\n")
        else:
            analysis.append("- 无贡献因素\n")

        analysis.append("\n")
        return "".join(analysis)

    def _generate_recommendations(
        self,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成建议措施"""
        section = ["## 建议措施\n"]

        section.append("### 立即行动\n")
        recommendations = risk_assessment.get('recommendations', [])
        if recommendations:
            for i, rec in enumerate(recommendations[:3], 1):
                section.append(f"{i}. {rec}\n")

        section.append("\n### 预防措施\n")
        # 从分析结果中获取预防措施
        if recommendations and len(recommendations) > 3:
            for i, rec in enumerate(recommendations[3:], 1):
                section.append(f"{i}. {rec}\n")

        section.append("\n### 长期改进\n")
        section.append("1. 建立持续监控机制\n")
        section.append("2. 定期进行安全培训\n")
        section.append("3. 更新安全操作规程\n")
        section.append("4. 投资安全技术升级\n")

        section.append("\n")
        return "".join(section)

    def _generate_appendix(self, event_data: Dict) -> str:
        """生成附录"""
        appendix = ["## 附录\n"]

        appendix.append("### 数据来源\n")
        data_sources = event_data.get('data_sources', [])
        if data_sources:
            for source in data_sources:
                appendix.append(f"- {source}\n")
        else:
            appendix.append("- 无数据来源信息\n")

        appendix.append("\n### 标注信息\n")
        appendix.append(f"- **标注人员**: {event_data.get('labeled_by', 'N/A')}\n")
        appendix.append(f"- **审核人员**: {event_data.get('reviewed_by', 'N/A')}\n")
        appendix.append(f"- **标注状态**: {event_data.get('label_status', 'N/A')}\n")

        appendix.append("\n### 备注\n")
        notes = event_data.get('notes', '')
        if notes:
            appendix.append(f"{notes}\n")
        else:
            appendix.append("- 无备注\n")

        appendix.append("\n---\n")
        appendix.append(f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")

        return "".join(appendix)

    def _generate_html_report(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成HTML格式报告"""
        # 简化版HTML报告
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>碰撞事件分析报告 - {event_data.get('event_id', 'N/A')}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; border-bottom: 2px solid #ddd; padding-bottom: 10px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        .risk-critical {{ color: red; font-weight: bold; }}
        .risk-high {{ color: orange; font-weight: bold; }}
        .risk-medium {{ color: #ff9800; }}
    </style>
</head>
<body>
    <h1>叉车碰撞事件分析报告</h1>
    <p><strong>事件ID:</strong> {event_data.get('event_id', 'N/A')}</p>
    <p><strong>生成时间:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <h2>执行摘要</h2>
    <p><strong>主要原因:</strong> {analysis_result.get('primary_cause_name', 'N/A')}</p>
    <p><strong>风险等级:</strong> <span class="risk-{risk_assessment.get('overall_risk_level', 'low').lower()}">{risk_assessment.get('overall_risk_level', 'N/A')}</span></p>

    <h2>详细信息</h2>
    <p>详细内容请参考Markdown或JSON格式报告。</p>
</body>
</html>
"""
        return html

    def _generate_json_report(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成JSON格式报告"""
        report = {
            "report_metadata": {
                "version": self.report_version,
                "generated_at": datetime.now().isoformat(),
                "event_id": event_data.get('event_id', 'N/A')
            },
            "event_data": event_data,
            "analysis_result": analysis_result,
            "risk_assessment": risk_assessment
        }

        return json.dumps(report, indent=2, ensure_ascii=False)

    def generate_summary_report(
        self,
        events: List[Dict],
        time_period: str = "本月"
    ) -> str:
        """生成汇总报告"""
        summary = [f"# 碰撞事件汇总报告 - {time_period}\n"]
        summary.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        summary.append(f"## 统计概览\n")
        summary.append(f"- **事件总数**: {len(events)}\n")

        # 按严重程度统计
        severity_counts = {}
        for event in events:
            severity = event.get('severity', 'unknown')
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        summary.append(f"\n### 按严重程度分类\n")
        for severity, count in severity_counts.items():
            summary.append(f"- {severity}: {count}\n")

        # 按原因分类
        cause_counts = {}
        for event in events:
            cause = event.get('primary_cause_code', 'unknown')
            cause_counts[cause] = cause_counts.get(cause, 0) + 1

        summary.append(f"\n### 按原因分类\n")
        for cause, count in sorted(cause_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            summary.append(f"- {cause}: {count}\n")

        return "".join(summary)


if __name__ == "__main__":
    # 示例使用
    generator = ReportGenerator()

    event_data = {
        "event_id": "COL-2026-001",
        "timestamp": "2026-03-03 14:30:00",
        "location": "仓库A-通道3",
        "location_type": "aisle",
        "impact_type": "pedestrian",
        "severity": "serious",
        "forklift_id": "FL-001",
        "speed": 18.5,
        "load_weight": 2200,
        "fork_height": 2.5,
        "tilt_angle": 7.0,
        "operator_id": "OP-123",
        "operator_experience": 3,
        "operator_shift_hours": 6.5,
        "injury_count": 1,
        "collision_probability": 0.75,
        "data_completeness": 0.85,
        "fusion_confidence": 0.80,
        "detected_objects": [
            {"type": "person", "distance": 1.5, "position": "front", "confidence": 0.9}
        ],
        "contributing_factors": ["速度过快", "行人接近", "超载"],
        "labeled_by": "analyst-01"
    }

    analysis_result = {
        "primary_cause_code": "SPD001",
        "primary_cause_name": "超速行驶",
        "confidence": 0.9,
        "secondary_causes": [("PED001", 0.85), ("CAR001", 0.75)],
        "reasoning": [
            "检测到超速行驶: 18.5 km/h",
            "检测到行人距离过近: 1.5m",
            "货物超载: 2200kg"
        ],
        "evidence": {"speed": 18.5, "pedestrian": True}
    }

    risk_assessment = {
        "overall_risk_level": "HIGH",
        "overall_risk_score": 75.5,
        "mitigation_priority": "urgent",
        "estimated_cost": 125000,
        "probability_of_recurrence": 0.65,
        "risk_scores": [
            {"category": "personnel", "score": 85, "weight": 0.4, "description": "高人员安全风险"},
            {"category": "property", "score": 70, "weight": 0.25, "description": "高财产损失风险"}
        ],
        "severity_factors": {
            "speed": 0.74,
            "proximity": 0.85,
            "load": 0.88
        },
        "recommendations": [
            "立即停止相关作业，进行安全检查",
            "加强速度管理，安装速度限制器",
            "安装接近警报系统，加强行人管理"
        ]
    }

    # 生成Markdown报告
    report = generator.generate_collision_report(
        event_data,
        analysis_result,
        risk_assessment,
        format="markdown"
    )

    print(report)
