"""
规则引擎 - 基于规则的根因分析
使用预定义规则进行碰撞原因判断
"""
from typing import List, Dict, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from fusion.multimodal_fusion import FusedData
except ImportError:
    FusedData = Any


class RulePriority(Enum):
    """规则优先级"""
    CRITICAL = 1  # 最高优先级
    HIGH = 2
    MEDIUM = 3
    LOW = 4


@dataclass
class Rule:
    """规则定义"""
    rule_id: str
    name: str
    description: str
    priority: RulePriority
    condition: Callable[[FusedData], bool]  # 条件函数
    cause_code: str  # 对应的原因代码
    confidence: float  # 规则置信度
    message: str  # 触发时的消息


@dataclass
class RuleResult:
    """规则执行结果"""
    rule_id: str
    rule_name: str
    triggered: bool
    cause_code: str
    confidence: float
    message: str
    priority: RulePriority


class RuleEngine:
    """规则引擎"""

    def __init__(self):
        self.rules: List[Rule] = []
        self._initialize_rules()

    def _initialize_rules(self):
        """初始化规则库"""

        # 速度相关规则
        self.add_rule(Rule(
            rule_id="R001",
            name="严重超速",
            description="速度超过20 km/h",
            priority=RulePriority.CRITICAL,
            condition=lambda d: d.speed is not None and d.speed > 20,
            cause_code="SPD001",
            confidence=0.95,
            message="检测到严重超速"
        ))

        self.add_rule(Rule(
            rule_id="R002",
            name="中度超速",
            description="速度在15-20 km/h之间",
            priority=RulePriority.HIGH,
            condition=lambda d: d.speed is not None and 15 < d.speed <= 20,
            cause_code="SPD001",
            confidence=0.8,
            message="检测到中度超速"
        ))

        self.add_rule(Rule(
            rule_id="R003",
            name="紧急制动",
            description="加速度小于-4 m/s²",
            priority=RulePriority.CRITICAL,
            condition=lambda d: d.acceleration is not None and d.acceleration < -4,
            cause_code="SPD002",
            confidence=0.9,
            message="检测到紧急制动"
        ))

        self.add_rule(Rule(
            rule_id="R004",
            name="高速转弯",
            description="转弯时速度过快且倾斜角度大",
            priority=RulePriority.HIGH,
            condition=lambda d: (d.speed is not None and d.speed > 12 and
                               d.tilt_angle is not None and abs(d.tilt_angle) > 6),
            cause_code="SPD003",
            confidence=0.85,
            message="高速转弯，存在侧翻风险"
        ))

        # 行人相关规则
        self.add_rule(Rule(
            rule_id="R005",
            name="行人极近距离",
            description="检测到行人距离小于1米",
            priority=RulePriority.CRITICAL,
            condition=lambda d: any(
                obj.get("type") == "person" and obj.get("distance", 999) < 1.0
                for obj in (d.detected_objects or [])
            ),
            cause_code="PED001",
            confidence=0.95,
            message="行人距离极近，紧急情况"
        ))

        self.add_rule(Rule(
            rule_id="R006",
            name="行人近距离",
            description="检测到行人距离小于2米",
            priority=RulePriority.HIGH,
            condition=lambda d: any(
                obj.get("type") == "person" and obj.get("distance", 999) < 2.0
                for obj in (d.detected_objects or [])
            ),
            cause_code="PED001",
            confidence=0.85,
            message="行人距离过近"
        ))

        self.add_rule(Rule(
            rule_id="R007",
            name="行驶中遇行人",
            description="叉车行驶中检测到行人",
            priority=RulePriority.HIGH,
            condition=lambda d: (d.speed is not None and d.speed > 5 and
                               any(obj.get("type") == "person"
                                   for obj in (d.detected_objects or []))),
            cause_code="PED002",
            confidence=0.8,
            message="行驶中检测到行人"
        ))

        # 货物相关规则
        self.add_rule(Rule(
            rule_id="R008",
            name="严重超载",
            description="载重超过2500kg",
            priority=RulePriority.CRITICAL,
            condition=lambda d: d.load_weight is not None and d.load_weight > 2500,
            cause_code="CAR001",
            confidence=0.95,
            message="严重超载"
        ))

        self.add_rule(Rule(
            rule_id="R009",
            name="超载",
            description="载重超过2000kg",
            priority=RulePriority.HIGH,
            condition=lambda d: d.load_weight is not None and d.load_weight > 2000,
            cause_code="CAR001",
            confidence=0.85,
            message="货物超载"
        ))

        self.add_rule(Rule(
            rule_id="R010",
            name="严重倾斜",
            description="倾斜角度超过10度",
            priority=RulePriority.CRITICAL,
            condition=lambda d: d.tilt_angle is not None and abs(d.tilt_angle) > 10,
            cause_code="CAR002",
            confidence=0.9,
            message="严重倾斜，货物不稳"
        ))

        self.add_rule(Rule(
            rule_id="R011",
            name="货叉过高行驶",
            description="货叉高度超过2米且速度较快",
            priority=RulePriority.HIGH,
            condition=lambda d: (d.fork_height is not None and d.fork_height > 2.0 and
                               d.speed is not None and d.speed > 8),
            cause_code="CAR003",
            confidence=0.8,
            message="货叉过高且速度较快"
        ))

        # 视野相关规则
        self.add_rule(Rule(
            rule_id="R012",
            name="倒车遇障碍",
            description="倒车时后方检测到障碍物",
            priority=RulePriority.HIGH,
            condition=lambda d: (d.speed is not None and d.speed < 0 and
                               any(obj.get("position") == "rear"
                                   for obj in (d.detected_objects or []))),
            cause_code="VIS001",
            confidence=0.85,
            message="倒车时后方有障碍物"
        ))

        self.add_rule(Rule(
            rule_id="R013",
            name="高货叉遮挡",
            description="货叉高度可能遮挡视线",
            priority=RulePriority.MEDIUM,
            condition=lambda d: (d.fork_height is not None and d.fork_height > 1.8 and
                               any(obj.get("position") == "front"
                                   for obj in (d.detected_objects or []))),
            cause_code="VIS002",
            confidence=0.75,
            message="货叉可能遮挡前方视线"
        ))

        # 环境相关规则
        self.add_rule(Rule(
            rule_id="R014",
            name="湿滑地面高速",
            description="地面湿滑且速度较快",
            priority=RulePriority.HIGH,
            condition=lambda d: (d.environment is not None and
                               d.environment.floor_condition in ["wet", "icy", "oily"] and
                               d.speed is not None and d.speed > 10),
            cause_code="ENV001",
            confidence=0.9,
            message="地面湿滑且速度过快"
        ))

        self.add_rule(Rule(
            rule_id="R015",
            name="照明不足",
            description="照明水平低于标准",
            priority=RulePriority.MEDIUM,
            condition=lambda d: (d.environment is not None and
                               d.environment.lighting_level is not None and
                               d.environment.lighting_level < 100),
            cause_code="ENV002",
            confidence=0.75,
            message="照明不足"
        ))

        self.add_rule(Rule(
            rule_id="R016",
            name="狭窄通道",
            description="检测到两侧障碍物",
            priority=RulePriority.MEDIUM,
            condition=lambda d: len([obj for obj in (d.detected_objects or [])
                                    if obj.get("position") in ["left", "right"]]) >= 2,
            cause_code="ENV003",
            confidence=0.7,
            message="通道狭窄，两侧有障碍物"
        ))

        # 操作员相关规则
        self.add_rule(Rule(
            rule_id="R017",
            name="高风险操作",
            description="高碰撞概率下高速行驶",
            priority=RulePriority.CRITICAL,
            condition=lambda d: (d.collision_probability > 0.7 and
                               d.speed is not None and d.speed > 12),
            cause_code="OPR004",
            confidence=0.85,
            message="高风险情况下判断失误"
        ))

        self.add_rule(Rule(
            rule_id="R018",
            name="异常操作模式",
            description="速度变化异常",
            priority=RulePriority.MEDIUM,
            condition=lambda d: (d.acceleration is not None and
                               abs(d.acceleration) > 5),
            cause_code="OPR003",
            confidence=0.7,
            message="检测到异常操作模式"
        ))

        # 组合规则
        self.add_rule(Rule(
            rule_id="R019",
            name="多重风险因素",
            description="同时存在多个风险因素",
            priority=RulePriority.CRITICAL,
            condition=lambda d: len(d.contributing_factors or []) >= 3,
            cause_code="OPR003",
            confidence=0.8,
            message="存在多重风险因素"
        ))

    def add_rule(self, rule: Rule):
        """添加规则"""
        self.rules.append(rule)

    def remove_rule(self, rule_id: str):
        """移除规则"""
        self.rules = [r for r in self.rules if r.rule_id != rule_id]

    def evaluate(self, data: FusedData) -> List[RuleResult]:
        """评估所有规则"""
        results = []

        for rule in self.rules:
            try:
                triggered = rule.condition(data)
                results.append(RuleResult(
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    triggered=triggered,
                    cause_code=rule.cause_code,
                    confidence=rule.confidence if triggered else 0.0,
                    message=rule.message if triggered else "",
                    priority=rule.priority
                ))
            except Exception as e:
                # 规则执行失败，记录但不中断
                print(f"规则 {rule.rule_id} 执行失败: {e}")

        return results

    def get_triggered_rules(self, data: FusedData) -> List[RuleResult]:
        """获取所有触发的规则"""
        results = self.evaluate(data)
        triggered = [r for r in results if r.triggered]

        # 按优先级和置信度排序
        triggered.sort(key=lambda r: (r.priority.value, -r.confidence))

        return triggered

    def get_primary_cause(self, data: FusedData) -> Optional[RuleResult]:
        """获取主要原因（最高优先级的触发规则）"""
        triggered = self.get_triggered_rules(data)
        return triggered[0] if triggered else None

    def get_all_causes(self, data: FusedData) -> Dict[str, List[RuleResult]]:
        """获取所有原因，按原因代码分组"""
        triggered = self.get_triggered_rules(data)
        causes = {}

        for result in triggered:
            if result.cause_code not in causes:
                causes[result.cause_code] = []
            causes[result.cause_code].append(result)

        return causes

    def explain_decision(self, data: FusedData) -> str:
        """解释决策过程"""
        triggered = self.get_triggered_rules(data)

        if not triggered:
            return "未触发任何规则，无法确定碰撞原因"

        explanation = ["规则引擎分析结果:\n"]

        # 主要原因
        primary = triggered[0]
        explanation.append(f"主要原因: {primary.cause_code}")
        explanation.append(f"  规则: {primary.rule_name} ({primary.rule_id})")
        explanation.append(f"  优先级: {primary.priority.name}")
        explanation.append(f"  置信度: {primary.confidence:.2%}")
        explanation.append(f"  说明: {primary.message}\n")

        # 其他触发的规则
        if len(triggered) > 1:
            explanation.append("其他相关因素:")
            for result in triggered[1:]:
                explanation.append(f"  - {result.rule_name}: {result.message} "
                                 f"(置信度: {result.confidence:.2%})")

        return "\n".join(explanation)


if __name__ == "__main__":
    # 示例使用
    from datetime import datetime

    class MockFusedData:
        def __init__(self):
            self.timestamp = datetime.now()
            self.event_id = "TEST-001"
            self.video_collision_prob = 0.75
            self.detected_objects = [
                {"type": "person", "distance": 1.5, "position": "front"}
            ]
            self.speed = 22.0  # 超速
            self.acceleration = -2.5
            self.position = None
            self.heading = None
            self.load_weight = 2200  # 超载
            self.fork_height = 2.0
            self.tilt_angle = 5.0
            self.environment = None
            self.collision_probability = 0.8
            self.risk_level = "high"
            self.contributing_factors = ["速度过快", "行人接近", "超载"]
            self.data_completeness = 0.7
            self.fusion_confidence = 0.8

    engine = RuleEngine()
    data = MockFusedData()

    # 评估规则
    triggered = engine.get_triggered_rules(data)

    print(f"触发了 {len(triggered)} 条规则:\n")
    for result in triggered:
        print(f"[{result.priority.name}] {result.rule_name}")
        print(f"  原因代码: {result.cause_code}")
        print(f"  置信度: {result.confidence:.2%}")
        print(f"  消息: {result.message}\n")

    # 获取主要原因
    primary = engine.get_primary_cause(data)
    if primary:
        print(f"\n主要原因: {primary.cause_code} - {primary.rule_name}")

    # 解释决策
    print("\n" + "="*50)
    print(engine.explain_decision(data))
