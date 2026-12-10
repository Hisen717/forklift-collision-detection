"""
Natural Language Explainer
Generates human-readable explanations for collision detection decisions
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class Explanation:
    """Natural language explanation"""
    summary: str
    detailed_explanation: str
    key_factors: List[str]
    confidence_level: str
    risk_assessment: str
    recommendations: List[str]


class NaturalLanguageExplainer:
    """
    Generates natural language explanations for collision detection decisions
    Uses template-based NLG with dynamic content insertion
    """

    def __init__(self, language: str = "zh"):
        """
        Initialize NLG explainer

        Args:
            language: Language for explanations ("zh" for Chinese, "en" for English)
        """
        self.language = language
        self._load_templates()

    def _load_templates(self):
        """Load explanation templates"""
        if self.language == "zh":
            self.templates = {
                'collision_detected': "检测到{severity}碰撞风险，置信度{confidence}%。",
                'no_collision': "未检测到碰撞风险，环境安全。",
                'key_factor': "关键因素：{factor}（重要性：{importance}%）",
                'video_attention': "视觉系统主要关注{region}区域，检测到{objects}。",
                'sensor_data': "传感器数据显示：{sensor_info}。",
                'temporal_pattern': "在{time}秒时刻检测到异常行为。",
                'recommendation': "建议：{action}",
                'confidence_high': "高置信度",
                'confidence_medium': "中等置信度",
                'confidence_low': "低置信度",
                'severity_high': "严重",
                'severity_medium': "中等",
                'severity_low': "轻微"
            }
        else:  # English
            self.templates = {
                'collision_detected': "Detected {severity} collision risk with {confidence}% confidence.",
                'no_collision': "No collision risk detected. Environment is safe.",
                'key_factor': "Key factor: {factor} (importance: {importance}%)",
                'video_attention': "Visual system focuses on {region} area, detecting {objects}.",
                'sensor_data': "Sensor data shows: {sensor_info}.",
                'temporal_pattern': "Abnormal behavior detected at {time} seconds.",
                'recommendation': "Recommendation: {action}",
                'confidence_high': "high confidence",
                'confidence_medium': "medium confidence",
                'confidence_low': "low confidence",
                'severity_high': "severe",
                'severity_medium': "moderate",
                'severity_low': "minor"
            }

    def explain_prediction(
        self,
        prediction: float,
        feature_importances: List[Dict[str, Any]],
        attention_info: Optional[Dict[str, Any]] = None,
        sensor_data: Optional[Dict[str, Any]] = None,
        temporal_info: Optional[Dict[str, Any]] = None
    ) -> Explanation:
        """
        Generate comprehensive explanation for a prediction

        Args:
            prediction: Model prediction (0-1)
            feature_importances: List of important features
            attention_info: Visual attention information
            sensor_data: Sensor data information
            temporal_info: Temporal pattern information

        Returns:
            Explanation object
        """
        # Determine severity and confidence
        severity = self._determine_severity(prediction)
        confidence_level = self._determine_confidence_level(prediction)

        # Generate summary
        if prediction > 0.5:
            summary = self.templates['collision_detected'].format(
                severity=self.templates[f'severity_{severity}'],
                confidence=int(prediction * 100)
            )
        else:
            summary = self.templates['no_collision']

        # Generate detailed explanation
        detailed_parts = [summary]

        # Add key factors
        key_factors = []
        for feat in feature_importances[:5]:
            factor_text = self.templates['key_factor'].format(
                factor=self._translate_feature_name(feat.get('name', 'unknown')),
                importance=int(feat.get('importance', 0) * 100)
            )
            key_factors.append(factor_text)
            detailed_parts.append(factor_text)

        # Add visual attention info
        if attention_info:
            attention_text = self._explain_attention(attention_info)
            detailed_parts.append(attention_text)

        # Add sensor data info
        if sensor_data:
            sensor_text = self._explain_sensor_data(sensor_data)
            detailed_parts.append(sensor_text)

        # Add temporal patterns
        if temporal_info:
            temporal_text = self._explain_temporal_pattern(temporal_info)
            detailed_parts.append(temporal_text)

        detailed_explanation = "\n".join(detailed_parts)

        # Generate risk assessment
        risk_assessment = self._generate_risk_assessment(
            prediction, severity, feature_importances
        )

        # Generate recommendations
        recommendations = self._generate_recommendations(
            prediction, severity, feature_importances, sensor_data
        )

        return Explanation(
            summary=summary,
            detailed_explanation=detailed_explanation,
            key_factors=key_factors,
            confidence_level=confidence_level,
            risk_assessment=risk_assessment,
            recommendations=recommendations
        )

    def _determine_severity(self, prediction: float) -> str:
        """Determine severity level from prediction"""
        if prediction >= 0.8:
            return "high"
        elif prediction >= 0.5:
            return "medium"
        else:
            return "low"

    def _determine_confidence_level(self, prediction: float) -> str:
        """Determine confidence level"""
        # High confidence if prediction is close to 0 or 1
        distance_from_boundary = min(prediction, 1 - prediction)

        if distance_from_boundary < 0.2:
            return self.templates['confidence_high']
        elif distance_from_boundary < 0.35:
            return self.templates['confidence_medium']
        else:
            return self.templates['confidence_low']

    def _translate_feature_name(self, feature_name: str) -> str:
        """Translate feature name to human-readable form"""
        if self.language == "zh":
            translations = {
                'speed': '速度',
                'distance': '距离',
                'acceleration': '加速度',
                'proximity': '接近程度',
                'lighting': '光照条件',
                'floor_condition': '地面状况',
                'load_weight': '载重',
                'fork_height': '货叉高度',
                'tilt_angle': '倾斜角度',
                'object_detected': '检测到的物体',
                'trajectory': '运动轨迹',
                'relative_velocity': '相对速度'
            }
        else:
            translations = {
                'speed': 'speed',
                'distance': 'distance',
                'acceleration': 'acceleration',
                'proximity': 'proximity',
                'lighting': 'lighting condition',
                'floor_condition': 'floor condition',
                'load_weight': 'load weight',
                'fork_height': 'fork height',
                'tilt_angle': 'tilt angle',
                'object_detected': 'detected object',
                'trajectory': 'trajectory',
                'relative_velocity': 'relative velocity'
            }

        return translations.get(feature_name, feature_name)

    def _explain_attention(self, attention_info: Dict[str, Any]) -> str:
        """Explain visual attention patterns"""
        region = attention_info.get('focus_region', 'unknown')
        objects = attention_info.get('detected_objects', [])

        if self.language == "zh":
            objects_str = "、".join(objects) if objects else "未知物体"
        else:
            objects_str = ", ".join(objects) if objects else "unknown objects"

        return self.templates['video_attention'].format(
            region=region,
            objects=objects_str
        )

    def _explain_sensor_data(self, sensor_data: Dict[str, Any]) -> str:
        """Explain sensor data"""
        info_parts = []

        if 'speed' in sensor_data:
            if self.language == "zh":
                info_parts.append(f"速度{sensor_data['speed']:.1f}km/h")
            else:
                info_parts.append(f"speed {sensor_data['speed']:.1f}km/h")

        if 'distance' in sensor_data:
            if self.language == "zh":
                info_parts.append(f"距离{sensor_data['distance']:.1f}米")
            else:
                info_parts.append(f"distance {sensor_data['distance']:.1f}m")

        if 'acceleration' in sensor_data:
            if self.language == "zh":
                info_parts.append(f"加速度{sensor_data['acceleration']:.1f}m/s²")
            else:
                info_parts.append(f"acceleration {sensor_data['acceleration']:.1f}m/s²")

        sensor_info = "、".join(info_parts) if self.language == "zh" else ", ".join(info_parts)

        return self.templates['sensor_data'].format(sensor_info=sensor_info)

    def _explain_temporal_pattern(self, temporal_info: Dict[str, Any]) -> str:
        """Explain temporal patterns"""
        peak_time = temporal_info.get('peak_time', 0)

        return self.templates['temporal_pattern'].format(time=f"{peak_time:.1f}")

    def _generate_risk_assessment(
        self,
        prediction: float,
        severity: str,
        feature_importances: List[Dict[str, Any]]
    ) -> str:
        """Generate risk assessment text"""
        if self.language == "zh":
            if prediction > 0.8:
                return "风险评估：极高风险，需要立即采取行动。碰撞可能在数秒内发生。"
            elif prediction > 0.6:
                return "风险评估：高风险，建议立即减速并提高警惕。"
            elif prediction > 0.4:
                return "风险评估：中等风险，建议保持警惕并准备采取预防措施。"
            else:
                return "风险评估：低风险，当前环境相对安全，但仍需保持注意。"
        else:
            if prediction > 0.8:
                return "Risk Assessment: Critical risk, immediate action required. Collision may occur within seconds."
            elif prediction > 0.6:
                return "Risk Assessment: High risk, recommend immediate deceleration and heightened awareness."
            elif prediction > 0.4:
                return "Risk Assessment: Moderate risk, maintain vigilance and prepare preventive measures."
            else:
                return "Risk Assessment: Low risk, environment is relatively safe but attention still required."

    def _generate_recommendations(
        self,
        prediction: float,
        severity: str,
        feature_importances: List[Dict[str, Any]],
        sensor_data: Optional[Dict[str, Any]]
    ) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []

        if self.language == "zh":
            if prediction > 0.7:
                recommendations.append("立即停车或减速")
                recommendations.append("鸣笛警告周围人员")

            # Speed-based recommendations
            if sensor_data and sensor_data.get('speed', 0) > 15:
                recommendations.append("降低行驶速度至安全范围")

            # Distance-based recommendations
            if sensor_data and sensor_data.get('distance', 999) < 2:
                recommendations.append("增加与障碍物的距离")

            # Feature-based recommendations
            for feat in feature_importances[:3]:
                name = feat.get('name', '')
                if 'lighting' in name:
                    recommendations.append("改善照明条件或降低速度")
                elif 'floor' in name:
                    recommendations.append("注意地面状况，谨慎驾驶")
                elif 'load' in name:
                    recommendations.append("检查货物装载是否稳固")

            if not recommendations:
                recommendations.append("保持当前安全驾驶状态")

        else:  # English
            if prediction > 0.7:
                recommendations.append("Stop or decelerate immediately")
                recommendations.append("Sound horn to warn nearby personnel")

            if sensor_data and sensor_data.get('speed', 0) > 15:
                recommendations.append("Reduce speed to safe range")

            if sensor_data and sensor_data.get('distance', 999) < 2:
                recommendations.append("Increase distance from obstacles")

            for feat in feature_importances[:3]:
                name = feat.get('name', '')
                if 'lighting' in name:
                    recommendations.append("Improve lighting or reduce speed")
                elif 'floor' in name:
                    recommendations.append("Be cautious of floor conditions")
                elif 'load' in name:
                    recommendations.append("Check load stability")

            if not recommendations:
                recommendations.append("Maintain current safe driving state")

        return recommendations

    def explain_comparison(
        self,
        prediction1: float,
        prediction2: float,
        scenario1: str,
        scenario2: str
    ) -> str:
        """
        Generate explanation comparing two scenarios

        Args:
            prediction1: First prediction
            prediction2: Second prediction
            scenario1: Description of first scenario
            scenario2: Description of second scenario

        Returns:
            Comparison explanation
        """
        diff = abs(prediction1 - prediction2)

        if self.language == "zh":
            if diff < 0.1:
                comparison = f"两个场景的风险水平相似（差异{diff*100:.1f}%）。"
            else:
                higher = scenario1 if prediction1 > prediction2 else scenario2
                lower = scenario2 if prediction1 > prediction2 else scenario1
                comparison = f"{higher}的碰撞风险明显高于{lower}（差异{diff*100:.1f}%）。"
        else:
            if diff < 0.1:
                comparison = f"Risk levels are similar between scenarios (difference {diff*100:.1f}%)."
            else:
                higher = scenario1 if prediction1 > prediction2 else scenario2
                lower = scenario2 if prediction1 > prediction2 else scenario1
                comparison = f"{higher} has significantly higher collision risk than {lower} (difference {diff*100:.1f}%)."

        return comparison
