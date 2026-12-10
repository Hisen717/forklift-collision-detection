"""
PDF报告生成器
使用reportlab生成PDF格式报告
"""
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from typing import Dict, List, Optional
from datetime import datetime
import os


class PDFReportGenerator:
    """PDF报告生成器"""

    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._setup_styles()

    def _setup_styles(self):
        """设置样式"""
        # 标题样式
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))

        # 章节标题
        self.styles.add(ParagraphStyle(
            name='SectionTitle',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#3498db'),
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        ))

        # 正文样式
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            parent=self.styles['Normal'],
            fontSize=11,
            leading=16,
            spaceAfter=10
        ))

    def generate_pdf_report(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict,
        output_path: str,
        images: Optional[Dict[str, str]] = None
    ) -> str:
        """生成PDF报告"""

        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )

        story = []

        # 封面
        story.extend(self._create_cover_page(event_data))
        story.append(PageBreak())

        # 执行摘要
        story.extend(self._create_executive_summary(
            event_data, analysis_result, risk_assessment
        ))
        story.append(Spacer(1, 0.5*inch))

        # 事件详情
        story.extend(self._create_event_details(event_data))
        story.append(Spacer(1, 0.5*inch))

        # 根因分析
        story.extend(self._create_root_cause_section(analysis_result))
        story.append(Spacer(1, 0.5*inch))

        # 风险评估
        story.extend(self._create_risk_assessment_section(risk_assessment))
        story.append(PageBreak())

        # 可视化图表
        if images:
            story.extend(self._create_visualizations_section(images))
            story.append(PageBreak())

        # 建议措施
        story.extend(self._create_recommendations_section(risk_assessment))

        # 生成PDF
        doc.build(story)
        return output_path

    def _create_cover_page(self, event_data: Dict) -> List:
        """创建封面"""
        elements = []

        elements.append(Spacer(1, 2*inch))

        # 标题
        title = Paragraph(
            "叉车碰撞事件分析报告",
            self.styles['CustomTitle']
        )
        elements.append(title)
        elements.append(Spacer(1, 0.5*inch))

        # 事件ID
        event_id = Paragraph(
            f"<b>事件编号:</b> {event_data.get('event_id', 'N/A')}",
            self.styles['CustomBody']
        )
        elements.append(event_id)
        elements.append(Spacer(1, 0.3*inch))

        # 生成时间
        gen_time = Paragraph(
            f"<b>报告生成时间:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            self.styles['CustomBody']
        )
        elements.append(gen_time)
        elements.append(Spacer(1, 0.3*inch))

        # 严重程度
        severity = event_data.get('severity', 'unknown').upper()
        severity_text = Paragraph(
            f"<b>严重程度:</b> <font color='red'>{severity}</font>",
            self.styles['CustomBody']
        )
        elements.append(severity_text)

        return elements

    def _create_executive_summary(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> List:
        """创建执行摘要"""
        elements = []

        elements.append(Paragraph("执行摘要", self.styles['SectionTitle']))

        # 创建摘要表格
        data = [
            ['项目', '内容'],
            ['事件时间', event_data.get('timestamp', 'N/A')],
            ['事件地点', event_data.get('location', 'N/A')],
            ['主要原因', analysis_result.get('primary_cause_name', 'N/A')],
            ['置信度', f"{analysis_result.get('confidence', 0):.0%}"],
            ['风险等级', risk_assessment.get('overall_risk_level', 'N/A')],
            ['风险评分', f"{risk_assessment.get('overall_risk_score', 0):.1f}/100"],
            ['预估损失', f"¥{risk_assessment.get('estimated_cost', 0):,.0f}"]
        ]

        table = Table(data, colWidths=[4*cm, 12*cm])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ]))

        elements.append(table)
        return elements

    def _create_event_details(self, event_data: Dict) -> List:
        """创建事件详情"""
        elements = []

        elements.append(Paragraph("事件详情", self.styles['SectionTitle']))

        # 叉车信息
        elements.append(Paragraph("<b>叉车信息</b>", self.styles['CustomBody']))
        forklift_data = [
            ['叉车ID', event_data.get('forklift_id', 'N/A')],
            ['行驶速度', f"{event_data.get('speed', 'N/A')} km/h"],
            ['载重', f"{event_data.get('load_weight', 'N/A')} kg"],
            ['货叉高度', f"{event_data.get('fork_height', 'N/A')} m"],
            ['倾斜角度', f"{event_data.get('tilt_angle', 'N/A')}°"]
        ]

        table = Table(forklift_data, colWidths=[5*cm, 11*cm])
        table.setStyle(self._get_detail_table_style())
        elements.append(table)
        elements.append(Spacer(1, 0.3*inch))

        # 操作员信息
        elements.append(Paragraph("<b>操作员信息</b>", self.styles['CustomBody']))
        operator_data = [
            ['操作员ID', event_data.get('operator_id', 'N/A')],
            ['工作经验', f"{event_data.get('operator_experience', 'N/A')} 年"],
            ['当班时长', f"{event_data.get('operator_shift_hours', 'N/A')} 小时"]
        ]

        table = Table(operator_data, colWidths=[5*cm, 11*cm])
        table.setStyle(self._get_detail_table_style())
        elements.append(table)

        return elements

    def _create_root_cause_section(self, analysis_result: Dict) -> List:
        """创建根因分析章节"""
        elements = []

        elements.append(Paragraph("根因分析", self.styles['SectionTitle']))

        # 主要原因
        primary = Paragraph(
            f"<b>主要原因:</b> {analysis_result.get('primary_cause_name', 'N/A')} "
            f"(置信度: {analysis_result.get('confidence', 0):.0%})",
            self.styles['CustomBody']
        )
        elements.append(primary)
        elements.append(Spacer(1, 0.2*inch))

        # 次要原因
        secondary_causes = analysis_result.get('secondary_causes', [])
        if secondary_causes:
            elements.append(Paragraph("<b>次要原因:</b>", self.styles['CustomBody']))
            for code, conf in secondary_causes[:3]:
                cause_text = Paragraph(
                    f"• {code}: {conf:.0%}",
                    self.styles['CustomBody']
                )
                elements.append(cause_text)

        elements.append(Spacer(1, 0.2*inch))

        # 分析推理
        reasoning = analysis_result.get('reasoning', [])
        if reasoning:
            elements.append(Paragraph("<b>分析推理:</b>", self.styles['CustomBody']))
            for i, reason in enumerate(reasoning[:5], 1):
                reason_text = Paragraph(
                    f"{i}. {reason}",
                    self.styles['CustomBody']
                )
                elements.append(reason_text)

        return elements

    def _create_risk_assessment_section(self, risk_assessment: Dict) -> List:
        """创建风险评估章节"""
        elements = []

        elements.append(Paragraph("风险评估", self.styles['SectionTitle']))

        # 总体风险
        risk_data = [
            ['评估项', '结果'],
            ['风险等级', risk_assessment.get('overall_risk_level', 'N/A')],
            ['风险评分', f"{risk_assessment.get('overall_risk_score', 0):.1f}/100"],
            ['缓解优先级', risk_assessment.get('mitigation_priority', 'N/A')],
            ['再次发生概率', f"{risk_assessment.get('probability_of_recurrence', 0):.0%}"]
        ]

        table = Table(risk_data, colWidths=[5*cm, 11*cm])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e74c3c')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ]))

        elements.append(table)
        return elements

    def _create_visualizations_section(self, images: Dict[str, str]) -> List:
        """创建可视化章节"""
        elements = []

        elements.append(Paragraph("可视化分析", self.styles['SectionTitle']))

        for title, img_path in images.items():
            if os.path.exists(img_path):
                elements.append(Paragraph(f"<b>{title}</b>", self.styles['CustomBody']))
                elements.append(Spacer(1, 0.1*inch))

                # 添加图片
                img = Image(img_path, width=6*inch, height=4*inch)
                elements.append(img)
                elements.append(Spacer(1, 0.3*inch))

        return elements

    def _create_recommendations_section(self, risk_assessment: Dict) -> List:
        """创建建议措施章节"""
        elements = []

        elements.append(Paragraph("建议措施", self.styles['SectionTitle']))

        recommendations = risk_assessment.get('recommendations', [])
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                rec_text = Paragraph(
                    f"{i}. {rec}",
                    self.styles['CustomBody']
                )
                elements.append(rec_text)
        else:
            elements.append(Paragraph("暂无建议", self.styles['CustomBody']))

        return elements

    def _get_detail_table_style(self) -> TableStyle:
        """获取详情表格样式"""
        return TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ])
