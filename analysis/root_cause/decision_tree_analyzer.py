"""
根因分析引擎 - 决策树分析器
使用决策树算法分析碰撞根本原因
"""
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import sys
import os

# 添加父目录到路径以导入taxonomy模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from taxonomy.collision_taxonomy import CollisionCategory, CollisionTaxonomy
    from fusion.multimodal_fusion import FusedData
except ImportError:
    # 如果导入失败，定义基本类型
    class CollisionCategory(Enum):
        VISIBILITY = "visibility"
        SPEED = "speed"
        PEDESTRIAN = "pedestrian"
        CARGO = "cargo"
        ENVIRONMENT = "environment"
        OPERATOR = "operator"
        EQUIPMENT = "equipment"
        PROCEDURE = "procedure"


@dataclass
class AnalysisResult:
    """分析结果"""
    primary_cause_code: str
    primary_cause_name: str
    confidence: float
    secondary_causes: List[Tuple[str, float]]  # (code, confidence)
    reasoning: List[str]  # 推理过程
    evidence: Dict[str, any]  # 支持证据


class DecisionTreeAnalyzer:
    """决策树根因分析器"""

    def __init__(self):
        self.min_confidence = 0.3
        self.speed_threshold = 15.0  # km/h
        self.proximity_threshold = 2.0  # m
        self.tilt_threshold = 8.0  # degrees

    def analyze(self, fused_data: FusedData) -> AnalysisResult:
        """分析碰撞根因"""

        reasoning = []
        evidence = {}
        candidates = []  # (code, confidence, reason)

        # 1. 检查速度相关问题
        speed_result = self._check_speed_issues(fused_data)
        if speed_result:
            candidates.append(speed_result)
            reasoning.append(speed_result[2])
            evidence["speed"] = fused_data.speed

        # 2. 检查视野问题
        visibility_result = self._check_visibility_issues(fused_data)
        if visibility_result:
            candidates.append(visibility_result)
            reasoning.append(visibility_result[2])
            evidence["visibility"] = {
                "detected_objects": fused_data.detected_objects,
                "video_prob": fused_data.video_collision_prob
            }

        # 3. 检查行人相关
        pedestrian_result = self._check_pedestrian_issues(fused_data)
        if pedestrian_result:
            candidates.append(pedestrian_result)
            reasoning.append(pedestrian_result[2])
            evidence["pedestrian"] = True

        # 4. 检查货物相关
        cargo_result = self._check_cargo_issues(fused_data)
        if cargo_result:
            candidates.append(cargo_result)
            reasoning.append(cargo_result[2])
            evidence["cargo"] = {
                "load": fused_data.load_weight,
                "height": fused_data.fork_height,
                "tilt": fused_data.tilt_angle
            }

        # 5. 检查环境因素
        environment_result = self._check_environment_issues(fused_data)
        if environment_result:
            candidates.append(environment_result)
            reasoning.append(environment_result[2])
            evidence["environment"] = fused_data.environment

        # 6. 检查操作员因素
        operator_result = self._check_operator_issues(fused_data)
        if operator_result:
            candidates.append(operator_result)
            reasoning.append(operator_result[2])
            evidence["operator"] = {
                "acceleration": fused_data.acceleration,
                "speed": fused_data.speed
            }

        # 如果没有找到明确原因，使用默认分析
        if not candidates:
            candidates.append(self._default_analysis(fused_data))
            reasoning.append("基于综合数据的默认分析")

        # 排序候选原因
        candidates.sort(key=lambda x: x[1], reverse=True)

        # 选择主要原因
        primary_code, primary_conf, primary_reason = candidates[0]

        # 获取原因名称
        try:
            subcat = CollisionTaxonomy.get_subcategory(primary_code)
            primary_name = subcat.name if subcat else primary_code
        except:
            primary_name = primary_code

        # 次要原因
        secondary_causes = [(code, conf) for code, conf, _ in candidates[1:4]]

        return AnalysisResult(
            primary_cause_code=primary_code,
            primary_cause_name=primary_name,
            confidence=primary_conf,
            secondary_causes=secondary_causes,
            reasoning=reasoning,
            evidence=evidence
        )

    def _check_speed_issues(self, data: FusedData) -> Optional[Tuple[str, float, str]]:
        """检查速度相关问题"""
        if data.speed is None:
            return None

        # 超速
        if data.speed > self.speed_threshold:
            confidence = min(0.9, 0.5 + (data.speed - self.speed_threshold) / 20.0)
            reason = f"检测到超速行驶: {data.speed:.1f} km/h (限速 {self.speed_threshold} km/h)"
            return ("SPD001", confidence, reason)

        # 急刹车
        if data.acceleration is not None and data.acceleration < -3.0:
            confidence = min(0.85, 0.5 + abs(data.acceleration) / 10.0)
            reason = f"检测到急刹车: {data.acceleration:.1f} m/s²"
            return ("SPD002", confidence, reason)

        # 转弯速度过快（基于倾斜角度和速度）
        if data.tilt_angle and abs(data.tilt_angle) > 5 and data.speed > 10:
            confidence = 0.7
            reason = f"转弯时速度过快: {data.speed:.1f} km/h, 倾斜 {data.tilt_angle:.1f}°"
            return ("SPD003", confidence, reason)

        return None

    def _check_visibility_issues(self, data: FusedData) -> Optional[Tuple[str, float, str]]:
        """检查视野问题"""
        if not data.detected_objects:
            return None

        # 检查后方障碍物
        rear_objects = [obj for obj in data.detected_objects
                       if obj.get("position") == "rear"]
        if rear_objects and data.speed and data.speed < 0:  # 倒车
            confidence = 0.8
            reason = "倒车时检测到后方障碍物"
            return ("VIS001", confidence, reason)

        # 检查货叉遮挡
        if data.fork_height and data.fork_height > 1.5:
            front_objects = [obj for obj in data.detected_objects
                           if obj.get("position") == "front"]
            if front_objects:
                confidence = 0.75
                reason = f"货叉高度 {data.fork_height:.1f}m 可能遮挡视线"
                return ("VIS002", confidence, reason)

        # 转角盲区
        if data.heading is not None:
            # 检测是否在转弯
            turning = abs(data.acceleration or 0) > 1.0
            if turning and data.detected_objects:
                confidence = 0.7
                reason = "转弯时检测到障碍物，可能存在盲区"
                return ("VIS003", confidence, reason)

        return None

    def _check_pedestrian_issues(self, data: FusedData) -> Optional[Tuple[str, float, str]]:
        """检查行人相关问题"""
        if not data.detected_objects:
            return None

        # 检测行人
        pedestrians = [obj for obj in data.detected_objects
                      if obj.get("type") == "person"]

        if pedestrians:
            # 行人违规穿行
            for ped in pedestrians:
                distance = ped.get("distance", float('inf'))
                if distance < self.proximity_threshold:
                    confidence = 0.9
                    reason = f"检测到行人距离过近: {distance:.1f}m"
                    return ("PED001", confidence, reason)

            # 行人未注意叉车
            if data.speed and data.speed > 5:
                confidence = 0.85
                reason = "叉车行驶中检测到行人"
                return ("PED002", confidence, reason)

        return None

    def _check_cargo_issues(self, data: FusedData) -> Optional[Tuple[str, float, str]]:
        """检查货物相关问题"""

        # 货物超载（假设最大载重2000kg）
        if data.load_weight and data.load_weight > 2000:
            confidence = 0.85
            reason = f"货物超载: {data.load_weight:.0f}kg (限重 2000kg)"
            return ("CAR001", confidence, reason)

        # 货物不稳（基于倾斜角度）
        if data.tilt_angle and abs(data.tilt_angle) > self.tilt_threshold:
            confidence = 0.75
            reason = f"倾斜角度过大: {data.tilt_angle:.1f}° (安全范围 ±{self.tilt_threshold}°)"
            return ("CAR002", confidence, reason)

        # 货叉高度不当
        if data.fork_height:
            if data.fork_height > 3.0 and data.speed and data.speed > 5:
                confidence = 0.7
                reason = f"货叉过高 ({data.fork_height:.1f}m) 且速度较快"
                return ("CAR003", confidence, reason)

        return None

    def _check_environment_issues(self, data: FusedData) -> Optional[Tuple[str, float, str]]:
        """检查环境因素"""
        if not data.environment:
            return None

        env = data.environment

        # 地面湿滑
        if env.floor_condition in ["wet", "icy", "oily"]:
            confidence = 0.8
            reason = f"地面状况: {env.floor_condition}"
            return ("ENV001", confidence, reason)

        # 照明不足
        if env.lighting_level and env.lighting_level < 100:
            confidence = 0.75
            reason = f"照明不足: {env.lighting_level:.0f} lux (标准 >100 lux)"
            return ("ENV002", confidence, reason)

        # 通道狭窄（基于检测到的障碍物）
        if data.detected_objects:
            side_objects = [obj for obj in data.detected_objects
                          if obj.get("position") in ["left", "right"]]
            if len(side_objects) >= 2:
                confidence = 0.65
                reason = "检测到两侧障碍物，通道可能狭窄"
                return ("ENV003", confidence, reason)

        return None

    def _check_operator_issues(self, data: FusedData) -> Optional[Tuple[str, float, str]]:
        """检查操作员因素"""

        # 疲劳驾驶（基于反应时间 - 需要额外数据）
        # 这里使用速度和加速度的异常模式作为代理指标
        if data.speed and data.acceleration:
            # 速度波动大可能表示注意力不集中
            if abs(data.acceleration) > 4.0:
                confidence = 0.6
                reason = "检测到异常的速度变化，可能存在操作不当"
                return ("OPR003", confidence, reason)

        # 判断失误（基于碰撞概率和速度）
        if data.collision_probability > 0.6 and data.speed and data.speed > 10:
            confidence = 0.7
            reason = "高碰撞风险下仍保持较高速度，可能存在判断失误"
            return ("OPR004", confidence, reason)

        return None

    def _default_analysis(self, data: FusedData) -> Tuple[str, float, str]:
        """默认分析（当无法确定具体原因时）"""

        # 基于碰撞概率选择最可能的类别
        if data.video_collision_prob > 0.5:
            return ("VIS001", 0.5, "视频检测到潜在碰撞，但无法确定具体原因")

        if data.speed and data.speed > 10:
            return ("SPD001", 0.4, "速度较快，可能是速度相关问题")

        return ("OPR003", 0.3, "无法确定具体原因，可能是操作不当")


if __name__ == "__main__":
    # 示例使用
    from datetime import datetime

    # 创建模拟数据
    class MockFusedData:
        def __init__(self):
            self.timestamp = datetime.now()
            self.event_id = "TEST-001"
            self.video_collision_prob = 0.75
            self.detected_objects = [
                {"type": "person", "distance": 1.5, "position": "front"}
            ]
            self.speed = 18.5
            self.acceleration = -2.5
            self.position = None
            self.heading = None
            self.load_weight = 1500
            self.fork_height = 2.0
            self.tilt_angle = 5.0
            self.environment = None
            self.collision_probability = 0.8
            self.risk_level = "high"
            self.contributing_factors = []
            self.data_completeness = 0.7
            self.fusion_confidence = 0.8

    analyzer = DecisionTreeAnalyzer()
    fused_data = MockFusedData()

    result = analyzer.analyze(fused_data)

    print("根因分析结果:")
    print(f"  主要原因: {result.primary_cause_code} - {result.primary_cause_name}")
    print(f"  置信度: {result.confidence:.2%}")
    print(f"\n次要原因:")
    for code, conf in result.secondary_causes:
        print(f"    {code}: {conf:.2%}")
    print(f"\n推理过程:")
    for reason in result.reasoning:
        print(f"    - {reason}")
