"""
完整示例：生成碰撞分析报告
演示所有功能的使用
"""
import sys
import os
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from report_generator import ReportGenerator
from template_manager import ReportTemplateManager


def create_sample_data():
    """创建示例数据"""

    # 事件数据
    event_data = {
        "event_id": "COL-2026-001",
        "timestamp": "2026-03-09 14:30:00",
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
        "collision_frame": 150,

        # 轨迹数据
        "trajectory_data": [
            {
                "type": "forklift",
                "points": [
                    (10, 10), (15, 12), (20, 15), (25, 18), (30, 20)
                ]
            },
            {
                "type": "person",
                "points": [
                    (30, 5), (30, 10), (30, 15), (30, 20), (30, 22)
                ]
            }
        ],

        # 碰撞点
        "collision_point": (30, 20),

        # 碰撞区域（用于热图）
        "collision_zones": [
            {"x": 30, "y": 20, "intensity": 10},
            {"x": 28, "y": 18, "intensity": 8},
            {"x": 32, "y": 22, "intensity": 7},
            {"x": 25, "y": 15, "intensity": 5},
            {"x": 35, "y": 25, "intensity": 4}
        ],

        # 仓库尺寸
        "warehouse_dims": (100, 80),

        # 时间线事件
        "timeline_events": [
            {"time_offset": -10, "type": "normal", "description": "叉车启动"},
            {"time_offset": -7, "type": "normal", "description": "加速至18 km/h"},
            {"time_offset": -5, "type": "warning", "description": "检测到行人"},
            {"time_offset": -3, "type": "warning", "description": "距离过近警告"},
            {"time_offset": -1, "type": "warning", "description": "碰撞预警"},
            {"time_offset": 0, "type": "critical", "description": "碰撞发生"},
            {"time_offset": 1, "type": "response", "description": "紧急制动"},
            {"time_offset": 3, "type": "response", "description": "叉车停止"},
            {"time_offset": 5, "type": "normal", "description": "事件记录"}
        ],

        "detected_objects": [
            {"type": "person", "distance": 1.5, "position": "front", "confidence": 0.9}
        ],
        "contributing_factors": ["速度过快", "行人接近", "超载"],
        "labeled_by": "analyst-01"
    }

    # 分析结果
    analysis_result = {
        "primary_cause_code": "SPD001",
        "primary_cause_name": "超速行驶",
        "confidence": 0.9,
        "secondary_causes": [
            ("PED001", 0.85),
            ("CAR001", 0.75),
            ("VIS001", 0.65)
        ],
        "reasoning": [
            "检测到超速行驶: 18.5 km/h，超过安全限速15 km/h",
            "检测到行人距离过近: 1.5m，低于安全距离3m",
            "货物超载: 2200kg，超过额定载重2000kg",
            "操作员连续工作6.5小时，可能存在疲劳",
            "通道区域视线受阻，能见度较低"
        ],
        "evidence": {
            "speed": 18.5,
            "pedestrian": True,
            "distance": 1.5,
            "overload": True
        }
    }

    # 风险评估
    risk_assessment = {
        "overall_risk_level": "HIGH",
        "overall_risk_score": 75.5,
        "mitigation_priority": "urgent",
        "estimated_cost": 125000,
        "probability_of_recurrence": 0.65,
        "risk_scores": [
            {"category": "人员安全", "score": 85, "weight": 0.4, "description": "高人员安全风险"},
            {"category": "财产损失", "score": 70, "weight": 0.25, "description": "高财产损失风险"},
            {"category": "运营影响", "score": 60, "weight": 0.2, "description": "中等运营影响"},
            {"category": "合规风险", "score": 50, "weight": 0.15, "description": "中等合规风险"}
        ],
        "severity_factors": {
            "speed": 0.74,
            "proximity": 0.85,
            "load": 0.88,
            "visibility": 0.65,
            "experience": 0.45
        },
        "recommendations": [
            "立即停止相关作业区域，进行全面安全检查",
            "对涉事操作员进行停岗培训和心理辅导",
            "在该通道安装速度限制器，强制限速至12 km/h",
            "部署接近警报系统，当行人距离小于5m时自动报警",
            "加强通道照明，提升能见度至300 lux以上",
            "实施载重监控系统，超载时禁止启动",
            "制定操作员轮班制度，单次连续工作不超过4小时",
            "在高风险区域设置行人专用通道和防护栏",
            "定期进行安全演练和应急响应培训",
            "建立碰撞事件数据库，进行趋势分析和预防"
        ]
    }

    return event_data, analysis_result, risk_assessment


def example_basic_reports():
    """示例1: 生成基本格式报告"""
    print("=" * 60)
    print("示例1: 生成基本格式报告")
    print("=" * 60)

    generator = ReportGenerator()
    event_data, analysis_result, risk_assessment = create_sample_data()

    # 生成Markdown报告
    print("\n生成Markdown报告...")
    markdown_report = generator.generate_collision_report(
        event_data,
        analysis_result,
        risk_assessment,
        format="markdown"
    )
    print(markdown_report[:500] + "...\n")

    # 生成JSON报告
    print("生成JSON报告...")
    json_report = generator.generate_collision_report(
        event_data,
        analysis_result,
        risk_assessment,
        format="json"
    )
    print(json_report[:300] + "...\n")


def example_with_visualizations():
    """示例2: 生成带可视化的报告"""
    print("=" * 60)
    print("示例2: 生成带可视化的报告")
    print("=" * 60)

    generator = ReportGenerator()
    event_data, analysis_result, risk_assessment = create_sample_data()

    output_dir = "./sample_reports/COL-2026-001"

    # 生成PDF报告（含可视化）
    print(f"\n生成PDF报告到 {output_dir}...")
    try:
        pdf_path = generator.generate_collision_report(
            event_data,
            analysis_result,
            risk_assessment,
            format="pdf",
            output_dir=output_dir,
            include_visualizations=True
        )
        print(f"✓ PDF报告已生成: {pdf_path}")
    except Exception as e:
        print(f"✗ PDF生成失败: {e}")

    # 生成交互式HTML报告
    print(f"\n生成交互式HTML报告到 {output_dir}...")
    try:
        html_path = generator.generate_collision_report(
            event_data,
            analysis_result,
            risk_assessment,
            format="interactive",
            output_dir=output_dir,
            include_visualizations=True
        )
        print(f"✓ 交互式报告已生成: {html_path}")
    except Exception as e:
        print(f"✗ HTML生成失败: {e}")


def example_natural_language():
    """示例3: 生成自然语言叙述"""
    print("=" * 60)
    print("示例3: 生成自然语言叙述")
    print("=" * 60)

    generator = ReportGenerator()
    event_data, analysis_result, risk_assessment = create_sample_data()

    print("\n生成自然语言报告...")
    narrative = generator.generate_natural_language_report(
        event_data,
        analysis_result,
        risk_assessment
    )
    print("\n" + narrative)


def example_custom_template():
    """示例4: 使用自定义模板"""
    print("=" * 60)
    print("示例4: 使用自定义模板")
    print("=" * 60)

    template_mgr = ReportTemplateManager()
    event_data, analysis_result, risk_assessment = create_sample_data()

    # 创建简化模板
    simple_template = """
碰撞事件快速报告
==================

事件: {{ event_id }}
时间: {{ event_time }}
地点: {{ event_location }}

原因: {{ primary_cause }} ({{ confidence }})
风险: {{ risk_level }} ({{ risk_score }}/100)

建议:
{% for rec in recommendations[:3] %}
- {{ rec }}
{% endfor %}
"""

    template_mgr.create_custom_template('simple.md', simple_template)

    # 准备上下文并渲染
    context = template_mgr.prepare_context(
        event_data,
        analysis_result,
        risk_assessment
    )

    report = template_mgr.render_template('simple.md', context)
    print("\n" + report)


def example_video_annotation():
    """示例5: 视频标注（模拟）"""
    print("=" * 60)
    print("示例5: 视频标注")
    print("=" * 60)

    print("\n注意: 此示例需要实际视频文件")
    print("模拟检测数据结构:")

    # 模拟检测数据
    detections = [
        {
            "frame": 0,
            "object_id": "forklift_1",
            "type": "forklift",
            "bbox": [100, 100, 200, 200],
            "confidence": 0.95,
            "risk_score": 0.3
        },
        {
            "frame": 0,
            "object_id": "person_1",
            "type": "person",
            "bbox": [300, 150, 350, 250],
            "confidence": 0.92,
            "risk_score": 0.2
        },
        {
            "frame": 150,
            "object_id": "forklift_1",
            "type": "forklift",
            "bbox": [280, 180, 380, 280],
            "confidence": 0.96,
            "risk_score": 0.9
        },
        {
            "frame": 150,
            "object_id": "person_1",
            "type": "person",
            "bbox": [290, 190, 340, 290],
            "confidence": 0.94,
            "risk_score": 0.95
        }
    ]

    print("\n检测数据示例:")
    for det in detections[:2]:
        print(f"  帧{det['frame']}: {det['type']} (置信度: {det['confidence']:.2f})")

    print("\n如果有视频文件，可以使用以下代码:")
    print("""
    generator = ReportGenerator()
    generator.generate_collision_report(
        event_data,
        analysis_result,
        risk_assessment,
        format="markdown",
        output_dir="./reports",
        include_video=True,
        video_path="./videos/collision.mp4",
        detections=detections
    )
    """)


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("碰撞分析报告生成系统 - 完整示例")
    print("=" * 60 + "\n")

    # 运行所有示例
    try:
        example_basic_reports()
        print("\n")

        example_with_visualizations()
        print("\n")

        example_natural_language()
        print("\n")

        example_custom_template()
        print("\n")

        example_video_annotation()
        print("\n")

        print("=" * 60)
        print("所有示例运行完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
