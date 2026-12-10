"""
自然语言生成模块
基于模板生成自然语言描述
"""
from typing import Dict, List, Optional
from datetime import datetime
import random


class NLGGenerator:
    """自然语言生成器"""

    def __init__(self):
        self.templates = self._load_templates()

    def _load_templates(self) -> Dict:
        """加载模板"""
        return {
            'collision_description': [
                "在{location}发生了一起{severity}的叉车碰撞事件，涉及{objects}。",
                "{location}区域发生叉车碰撞，严重程度为{severity}，碰撞对象包括{objects}。",
                "叉车在{location}与{objects}发生碰撞，事件严重程度评估为{severity}。"
            ],
            'cause_explanation': [
                "经分析，主要原因是{primary_cause}，置信度为{confidence}。",
                "根因分析显示，{primary_cause}是导致此次碰撞的主要原因（置信度：{confidence}）。",
                "系统识别出{primary_cause}为首要致因，分析置信度达到{confidence}。"
            ],
            'speed_factor': [
                "叉车行驶速度为{speed} km/h，{speed_assessment}。",
                "检测到叉车速度{speed} km/h，{speed_assessment}。"
            ],
            'load_factor': [
                "叉车载重{load} kg，{load_assessment}。",
                "货物重量为{load} kg，{load_assessment}。"
            ],
            'operator_factor': [
                "操作员工作经验{experience}年，当班时长{shift_hours}小时。",
                "驾驶员具有{experience}年经验，已连续工作{shift_hours}小时。"
            ],
            'risk_assessment': [
                "风险评估结果为{risk_level}级别，综合评分{risk_score}分。",
                "该事件风险等级为{risk_level}，风险评分达到{risk_score}分（满分100分）。"
            ],
            'recommendations': [
                "建议立即采取以下措施：{actions}。",
                "为防止类似事件再次发生，应当：{actions}。",
                "基于分析结果，提出如下改进建议：{actions}。"
            ]
        }

    def generate_collision_narrative(
        self,
        event_data: Dict,
        analysis_result: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成碰撞事件叙述"""
        narrative_parts = []

        # 1. 事件描述
        narrative_parts.append(self._generate_event_description(event_data))

        # 2. 时间和地点
        narrative_parts.append(self._generate_time_location(event_data))

        # 3. 原因分析
        narrative_parts.append(self._generate_cause_narrative(analysis_result))

        # 4. 关键因素
        narrative_parts.append(self._generate_factors_narrative(event_data))

        # 5. 风险评估
        narrative_parts.append(self._generate_risk_narrative(risk_assessment))

        # 6. 影响评估
        narrative_parts.append(self._generate_impact_narrative(event_data, risk_assessment))

        # 7. 建议措施
        narrative_parts.append(self._generate_recommendations_narrative(risk_assessment))

        return "\n\n".join(narrative_parts)

    def _generate_event_description(self, event_data: Dict) -> str:
        """生成事件描述"""
        location = event_data.get('location', '未知位置')
        severity = self._translate_severity(event_data.get('severity', 'unknown'))

        # 确定涉及对象
        objects = []
        impact_type = event_data.get('impact_type', '')
        if impact_type == 'pedestrian':
            objects.append('行人')
        elif impact_type == 'vehicle':
            objects.append('其他车辆')
        elif impact_type == 'structure':
            objects.append('建筑结构')
        elif impact_type == 'equipment':
            objects.append('设备')

        objects_str = '、'.join(objects) if objects else '未知对象'

        template = random.choice(self.templates['collision_description'])
        return template.format(
            location=location,
            severity=severity,
            objects=objects_str
        )

    def _generate_time_location(self, event_data: Dict) -> str:
        """生成时间地点描述"""
        timestamp = event_data.get('timestamp', '未知时间')
        location = event_data.get('location', '未知位置')
        location_type = self._translate_location_type(
            event_data.get('location_type', 'unknown')
        )

        return f"事件发生于{timestamp}，地点位于{location}（{location_type}区域）。"

    def _generate_cause_narrative(self, analysis_result: Dict) -> str:
        """生成原因叙述"""
        primary_cause = analysis_result.get('primary_cause_name', '未知原因')
        confidence = analysis_result.get('confidence', 0)
        confidence_str = f"{confidence:.0%}"

        template = random.choice(self.templates['cause_explanation'])
        narrative = template.format(
            primary_cause=primary_cause,
            confidence=confidence_str
        )

        # 添加次要原因
        secondary_causes = analysis_result.get('secondary_causes', [])
        if secondary_causes:
            causes_list = [f"{code}（{conf:.0%}）" for code, conf in secondary_causes[:2]]
            narrative += f" 次要原因包括：{' 和 '.join(causes_list)}。"

        return narrative

    def _generate_factors_narrative(self, event_data: Dict) -> str:
        """生成关键因素叙述"""
        factors = []

        # 速度因素
        speed = event_data.get('speed', 0)
        if speed > 0:
            speed_assessment = self._assess_speed(speed)
            template = random.choice(self.templates['speed_factor'])
            factors.append(template.format(speed=speed, speed_assessment=speed_assessment))

        # 载重因素
        load = event_data.get('load_weight', 0)
        if load > 0:
            load_assessment = self._assess_load(load)
            template = random.choice(self.templates['load_factor'])
            factors.append(template.format(load=load, load_assessment=load_assessment))

        # 操作员因素
        experience = event_data.get('operator_experience', 0)
        shift_hours = event_data.get('operator_shift_hours', 0)
        if experience > 0 or shift_hours > 0:
            template = random.choice(self.templates['operator_factor'])
            factors.append(template.format(
                experience=experience,
                shift_hours=shift_hours
            ))

        return "关键因素分析：" + " ".join(factors) if factors else "关键因素数据不足。"

    def _generate_risk_narrative(self, risk_assessment: Dict) -> str:
        """生成风险叙述"""
        risk_level = self._translate_risk_level(
            risk_assessment.get('overall_risk_level', 'UNKNOWN')
        )
        risk_score = risk_assessment.get('overall_risk_score', 0)

        template = random.choice(self.templates['risk_assessment'])
        narrative = template.format(
            risk_level=risk_level,
            risk_score=f"{risk_score:.1f}"
        )

        # 添加再次发生概率
        recurrence_prob = risk_assessment.get('probability_of_recurrence', 0)
        if recurrence_prob > 0:
            narrative += f" 在当前条件下，类似事件再次发生的概率为{recurrence_prob:.0%}。"

        return narrative

    def _generate_impact_narrative(
        self,
        event_data: Dict,
        risk_assessment: Dict
    ) -> str:
        """生成影响评估叙述"""
        impacts = []

        # 人员伤害
        injury_count = event_data.get('injury_count', 0)
        if injury_count > 0:
            impacts.append(f"造成{injury_count}人受伤")

        # 经济损失
        estimated_cost = risk_assessment.get('estimated_cost', 0)
        if estimated_cost > 0:
            impacts.append(f"预估经济损失约¥{estimated_cost:,.0f}元")

        # 设备损坏
        if event_data.get('equipment_damage', False):
            impacts.append("设备受损")

        if impacts:
            return "事件影响：" + "，".join(impacts) + "。"
        else:
            return "事件影响：暂无明确损失统计。"

    def _generate_recommendations_narrative(self, risk_assessment: Dict) -> str:
        """生成建议措施叙述"""
        recommendations = risk_assessment.get('recommendations', [])

        if not recommendations:
            return "建议措施：待进一步分析后提供。"

        actions = "；".join(recommendations[:3])
        template = random.choice(self.templates['recommendations'])
        return template.format(actions=actions)

    def _translate_severity(self, severity: str) -> str:
        """翻译严重程度"""
        mapping = {
            'minor': '轻微',
            'moderate': '中等',
            'serious': '严重',
            'critical': '极严重',
            'fatal': '致命'
        }
        return mapping.get(severity.lower(), '未知')

    def _translate_location_type(self, location_type: str) -> str:
        """翻译位置类型"""
        mapping = {
            'aisle': '通道',
            'intersection': '交叉口',
            'loading_dock': '装卸区',
            'storage': '存储区',
            'open_area': '开放区域'
        }
        return mapping.get(location_type.lower(), '未知')

    def _translate_risk_level(self, risk_level: str) -> str:
        """翻译风险等级"""
        mapping = {
            'LOW': '低',
            'MEDIUM': '中',
            'HIGH': '高',
            'CRITICAL': '极高'
        }
        return mapping.get(risk_level.upper(), '未知')

    def _assess_speed(self, speed: float) -> str:
        """评估速度"""
        if speed > 20:
            return "超过安全限速，存在严重安全隐患"
        elif speed > 15:
            return "接近安全限速上限"
        elif speed > 10:
            return "速度适中"
        else:
            return "速度较慢"

    def _assess_load(self, load: float) -> str:
        """评估载重"""
        if load > 2500:
            return "超载运行，存在安全风险"
        elif load > 2000:
            return "接近额定载重"
        elif load > 1000:
            return "载重正常"
        else:
            return "轻载运行"
