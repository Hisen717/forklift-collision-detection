"""
安全风险评估模型
评估碰撞事件的风险等级和潜在影响
"""
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class RiskLevel(Enum):
    """风险等级"""
    MINIMAL = 1  # 最小风险
    LOW = 2  # 低风险
    MEDIUM = 3  # 中等风险
    HIGH = 4  # 高风险
    CRITICAL = 5  # 危急风险


class ImpactCategory(Enum):
    """影响类别"""
    PERSONNEL = "personnel"  # 人员安全
    PROPERTY = "property"  # 财产损失
    OPERATIONAL = "operational"  # 运营影响
    REPUTATION = "reputation"  # 声誉影响
    REGULATORY = "regulatory"  # 合规风险


@dataclass
class RiskScore:
    """风险评分"""
    category: ImpactCategory
    score: float  # 0-100
    weight: float  # 权重
    description: str


@dataclass
class RiskAssessment:
    """风险评估结果"""
    event_id: str
    timestamp: datetime
    overall_risk_level: RiskLevel
    overall_risk_score: float  # 0-100
    risk_scores: List[RiskScore]
    severity_factors: Dict[str, float]
    mitigation_priority: str  # immediate, urgent, high, medium, low
    estimated_cost: Optional[float]  # 预估损失（元）
    probability_of_recurrence: float  # 再次发生概率 0-1
    recommendations: List[str]


class RiskModel:
    """风险评估模型"""

    def __init__(self):
        # 影响类别权重
        self.category_weights = {
            ImpactCategory.PERSONNEL: 0.40,  # 人员安全最重要
            ImpactCategory.PROPERTY: 0.25,
            ImpactCategory.OPERATIONAL: 0.15,
            ImpactCategory.REPUTATION: 0.10,
            ImpactCategory.REGULATORY: 0.10
        }

        # 严重程度因素权重
        self.severity_weights = {
            "speed": 0.20,
            "proximity": 0.25,
            "load": 0.15,
            "environment": 0.15,
            "operator": 0.15,
            "equipment": 0.10
        }

    def assess_risk(
        self,
        event_id: str,
        collision_data: Dict,
        historical_data: Optional[List[Dict]] = None
    ) -> RiskAssessment:
        """评估风险"""

        timestamp = datetime.now()

        # 计算各类别风险评分
        risk_scores = self._calculate_risk_scores(collision_data)

        # 计算综合风险评分
        overall_score = sum(
            score.score * self.category_weights[score.category]
            for score in risk_scores
        )

        # 确定风险等级
        risk_level = self._determine_risk_level(overall_score)

        # 计算严重程度因素
        severity_factors = self._calculate_severity_factors(collision_data)

        # 确定缓解优先级
        mitigation_priority = self._determine_mitigation_priority(
            risk_level,
            severity_factors
        )

        # 估算损失
        estimated_cost = self._estimate_cost(collision_data, risk_scores)

        # 计算再次发生概率
        recurrence_prob = self._calculate_recurrence_probability(
            collision_data,
            historical_data
        )

        # 生成建议
        recommendations = self._generate_recommendations(
            risk_level,
            severity_factors,
            collision_data
        )

        return RiskAssessment(
            event_id=event_id,
            timestamp=timestamp,
            overall_risk_level=risk_level,
            overall_risk_score=overall_score,
            risk_scores=risk_scores,
            severity_factors=severity_factors,
            mitigation_priority=mitigation_priority,
            estimated_cost=estimated_cost,
            probability_of_recurrence=recurrence_prob,
            recommendations=recommendations
        )

    def _calculate_risk_scores(self, data: Dict) -> List[RiskScore]:
        """计算各类别风险评分"""
        scores = []

        # 人员安全风险
        personnel_score = self._assess_personnel_risk(data)
        scores.append(RiskScore(
            category=ImpactCategory.PERSONNEL,
            score=personnel_score,
            weight=self.category_weights[ImpactCategory.PERSONNEL],
            description=self._get_personnel_description(personnel_score)
        ))

        # 财产损失风险
        property_score = self._assess_property_risk(data)
        scores.append(RiskScore(
            category=ImpactCategory.PROPERTY,
            score=property_score,
            weight=self.category_weights[ImpactCategory.PROPERTY],
            description=self._get_property_description(property_score)
        ))

        # 运营影响风险
        operational_score = self._assess_operational_risk(data)
        scores.append(RiskScore(
            category=ImpactCategory.OPERATIONAL,
            score=operational_score,
            weight=self.category_weights[ImpactCategory.OPERATIONAL],
            description=self._get_operational_description(operational_score)
        ))

        # 声誉影响风险
        reputation_score = self._assess_reputation_risk(data)
        scores.append(RiskScore(
            category=ImpactCategory.REPUTATION,
            score=reputation_score,
            weight=self.category_weights[ImpactCategory.REPUTATION],
            description=self._get_reputation_description(reputation_score)
        ))

        # 合规风险
        regulatory_score = self._assess_regulatory_risk(data)
        scores.append(RiskScore(
            category=ImpactCategory.REGULATORY,
            score=regulatory_score,
            weight=self.category_weights[ImpactCategory.REGULATORY],
            description=self._get_regulatory_description(regulatory_score)
        ))

        return scores

    def _assess_personnel_risk(self, data: Dict) -> float:
        """评估人员安全风险"""
        score = 0.0

        # 检查是否涉及行人
        if data.get("detected_objects"):
            pedestrians = [obj for obj in data["detected_objects"]
                          if obj.get("type") == "person"]
            if pedestrians:
                score += 60
                # 距离越近风险越高
                min_distance = min(p.get("distance", 999) for p in pedestrians)
                if min_distance < 1.0:
                    score += 30
                elif min_distance < 2.0:
                    score += 20
                elif min_distance < 3.0:
                    score += 10

        # 速度因素
        speed = data.get("speed", 0)
        if speed > 20:
            score += 20
        elif speed > 15:
            score += 15
        elif speed > 10:
            score += 10

        # 碰撞概率
        collision_prob = data.get("collision_probability", 0)
        score += collision_prob * 20

        return min(score, 100)

    def _assess_property_risk(self, data: Dict) -> float:
        """评估财产损失风险"""
        score = 0.0

        # 速度因素
        speed = data.get("speed", 0)
        score += min(speed / 25.0 * 40, 40)

        # 载重因素
        load = data.get("load_weight", 0)
        if load > 2000:
            score += 30
        elif load > 1500:
            score += 20
        elif load > 1000:
            score += 10

        # 货叉高度
        fork_height = data.get("fork_height", 0)
        if fork_height > 3.0:
            score += 20
        elif fork_height > 2.0:
            score += 10

        # 碰撞概率
        collision_prob = data.get("collision_probability", 0)
        score += collision_prob * 20

        return min(score, 100)

    def _assess_operational_risk(self, data: Dict) -> float:
        """评估运营影响风险"""
        score = 30  # 基础分

        # 位置因素
        location_type = data.get("location_type", "")
        if location_type in ["loading_dock", "intersection"]:
            score += 30  # 关键区域
        elif location_type in ["aisle", "warehouse"]:
            score += 20

        # 时段因素
        time_of_day = data.get("time_of_day", "")
        if time_of_day in ["morning", "afternoon"]:
            score += 20  # 高峰时段

        # 严重程度
        severity = data.get("severity", "minor")
        if severity == "critical":
            score += 30
        elif severity == "serious":
            score += 20
        elif severity == "moderate":
            score += 10

        return min(score, 100)

    def _assess_reputation_risk(self, data: Dict) -> float:
        """评估声誉影响风险"""
        score = 20  # 基础分

        # 人员伤害
        injury_count = data.get("injury_count", 0)
        score += min(injury_count * 30, 50)

        # 严重程度
        severity = data.get("severity", "minor")
        if severity == "critical":
            score += 30
        elif severity == "serious":
            score += 20

        return min(score, 100)

    def _assess_regulatory_risk(self, data: Dict) -> float:
        """评估合规风险"""
        score = 10  # 基础分

        # 人员伤害
        injury_count = data.get("injury_count", 0)
        if injury_count > 0:
            score += 40

        # 严重程度
        severity = data.get("severity", "minor")
        if severity in ["critical", "serious"]:
            score += 30

        # 是否可预防
        if data.get("preventable", True):
            score += 20  # 可预防但未预防，合规风险更高

        return min(score, 100)

    def _get_personnel_description(self, score: float) -> str:
        if score >= 80:
            return "极高人员安全风险，可能造成严重伤亡"
        elif score >= 60:
            return "高人员安全风险，可能造成人员伤害"
        elif score >= 40:
            return "中等人员安全风险"
        elif score >= 20:
            return "低人员安全风险"
        else:
            return "最小人员安全风险"

    def _get_property_description(self, score: float) -> str:
        if score >= 80:
            return "极高财产损失风险，预计重大损失"
        elif score >= 60:
            return "高财产损失风险"
        elif score >= 40:
            return "中等财产损失风险"
        else:
            return "低财产损失风险"

    def _get_operational_description(self, score: float) -> str:
        if score >= 80:
            return "严重运营中断，影响业务连续性"
        elif score >= 60:
            return "显著运营影响"
        elif score >= 40:
            return "中等运营影响"
        else:
            return "轻微运营影响"

    def _get_reputation_description(self, score: float) -> str:
        if score >= 80:
            return "严重声誉损害"
        elif score >= 60:
            return "显著声誉影响"
        else:
            return "轻微声誉影响"

    def _get_regulatory_description(self, score: float) -> str:
        if score >= 80:
            return "严重合规违规，可能面临处罚"
        elif score >= 60:
            return "合规风险，需要报告"
        else:
            return "轻微合规影响"

    def _calculate_severity_factors(self, data: Dict) -> Dict[str, float]:
        """计算严重程度因素"""
        factors = {}

        # 速度因素
        speed = data.get("speed", 0)
        factors["speed"] = min(speed / 25.0, 1.0)

        # 接近程度
        proximity = 1.0
        if data.get("detected_objects"):
            distances = [obj.get("distance", 999) for obj in data["detected_objects"]]
            if distances:
                min_dist = min(distances)
                proximity = max(0, 1.0 - min_dist / 5.0)
        factors["proximity"] = proximity

        # 载重因素
        load = data.get("load_weight", 0)
        factors["load"] = min(load / 2500.0, 1.0)

        # 环境因素
        env_factor = 0.0
        if data.get("environment"):
            env = data["environment"]
            if hasattr(env, "floor_condition") and env.floor_condition in ["wet", "icy"]:
                env_factor += 0.5
            if hasattr(env, "lighting_level") and env.lighting_level and env.lighting_level < 100:
                env_factor += 0.3
        factors["environment"] = min(env_factor, 1.0)

        # 操作员因素
        operator_factor = 0.0
        if data.get("acceleration") and abs(data["acceleration"]) > 4:
            operator_factor += 0.5
        if data.get("collision_probability", 0) > 0.7:
            operator_factor += 0.3
        factors["operator"] = min(operator_factor, 1.0)

        # 设备因素（基于倾斜角度）
        tilt = data.get("tilt_angle", 0)
        factors["equipment"] = min(abs(tilt) / 15.0, 1.0)

        return factors

    def _determine_risk_level(self, score: float) -> RiskLevel:
        """确定风险等级"""
        if score >= 80:
            return RiskLevel.CRITICAL
        elif score >= 60:
            return RiskLevel.HIGH
        elif score >= 40:
            return RiskLevel.MEDIUM
        elif score >= 20:
            return RiskLevel.LOW
        else:
            return RiskLevel.MINIMAL

    def _determine_mitigation_priority(
        self,
        risk_level: RiskLevel,
        severity_factors: Dict[str, float]
    ) -> str:
        """确定缓解优先级"""
        if risk_level == RiskLevel.CRITICAL:
            return "immediate"
        elif risk_level == RiskLevel.HIGH:
            return "urgent"
        elif risk_level == RiskLevel.MEDIUM:
            # 检查是否有高严重程度因素
            if any(v > 0.8 for v in severity_factors.values()):
                return "high"
            return "medium"
        else:
            return "low"

    def _estimate_cost(self, data: Dict, risk_scores: List[RiskScore]) -> Optional[float]:
        """估算损失"""
        # 基于财产风险评分估算
        property_score = next(
            (s for s in risk_scores if s.category == ImpactCategory.PROPERTY),
            None
        )

        if not property_score:
            return None

        # 简单的线性估算模型
        base_cost = property_score.score * 1000  # 每分1000元

        # 根据载重调整
        load = data.get("load_weight", 0)
        if load > 0:
            base_cost += load * 2  # 每公斤2元

        # 根据人员伤害调整
        injury_count = data.get("injury_count", 0)
        if injury_count > 0:
            base_cost += injury_count * 50000  # 每人5万元

        return base_cost

    def _calculate_recurrence_probability(
        self,
        data: Dict,
        historical_data: Optional[List[Dict]]
    ) -> float:
        """计算再次发生概率"""
        prob = 0.3  # 基础概率

        # 如果是可预防的，概率更高
        if data.get("preventable", True):
            prob += 0.3

        # 根据历史数据调整
        if historical_data:
            # 检查相似事件
            cause_code = data.get("primary_cause_code", "")
            similar_events = [
                e for e in historical_data
                if e.get("primary_cause_code") == cause_code
            ]
            if len(similar_events) > 2:
                prob += 0.2

        # 根据严重程度因素调整
        if data.get("speed", 0) > 15:
            prob += 0.1
        if data.get("load_weight", 0) > 2000:
            prob += 0.1

        return min(prob, 1.0)

    def _generate_recommendations(
        self,
        risk_level: RiskLevel,
        severity_factors: Dict[str, float],
        data: Dict
    ) -> List[str]:
        """生成建议"""
        recommendations = []

        # 基于风险等级的通用建议
        if risk_level in [RiskLevel.CRITICAL, RiskLevel.HIGH]:
            recommendations.append("立即停止相关作业，进行安全检查")
            recommendations.append("对涉事人员进行安全培训")

        # 基于严重程度因素的具体建议
        if severity_factors.get("speed", 0) > 0.7:
            recommendations.append("加强速度管理，安装速度限制器")

        if severity_factors.get("proximity", 0) > 0.7:
            recommendations.append("安装接近警报系统，加强行人管理")

        if severity_factors.get("load", 0) > 0.7:
            recommendations.append("严格执行载重检查，安装超载警报")

        if severity_factors.get("environment", 0) > 0.7:
            recommendations.append("改善环境条件，加强地面维护和照明")

        if severity_factors.get("operator", 0) > 0.7:
            recommendations.append("加强操作员培训，实施疲劳管理")

        if severity_factors.get("equipment", 0) > 0.7:
            recommendations.append("检查设备状态，进行预防性维护")

        # 通用建议
        recommendations.append("更新安全操作规程")
        recommendations.append("定期进行安全审计")

        return recommendations


if __name__ == "__main__":
    # 示例使用
    model = RiskModel()

    collision_data = {
        "event_id": "COL-2026-001",
        "detected_objects": [
            {"type": "person", "distance": 1.5}
        ],
        "speed": 18.5,
        "acceleration": -3.0,
        "load_weight": 2200,
        "fork_height": 2.5,
        "tilt_angle": 7.0,
        "collision_probability": 0.75,
        "location_type": "aisle",
        "time_of_day": "morning",
        "severity": "serious",
        "injury_count": 1,
        "preventable": True,
        "primary_cause_code": "SPD001"
    }

    assessment = model.assess_risk("COL-2026-001", collision_data)

    print("风险评估结果:")
    print(f"  总体风险等级: {assessment.overall_risk_level.name}")
    print(f"  总体风险评分: {assessment.overall_risk_score:.1f}/100")
    print(f"  缓解优先级: {assessment.mitigation_priority}")
    print(f"  预估损失: ¥{assessment.estimated_cost:,.0f}")
    print(f"  再次发生概率: {assessment.probability_of_recurrence:.1%}")
    print(f"\n各类别风险评分:")
    for score in assessment.risk_scores:
        print(f"  {score.category.value}: {score.score:.1f}/100 - {score.description}")
    print(f"\n建议措施:")
    for i, rec in enumerate(assessment.recommendations, 1):
        print(f"  {i}. {rec}")
