"""
碰撞标签体系定义
用于标注碰撞事件的多维度标签系统
"""
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class SeverityLevel(Enum):
    """严重程度等级"""
    MINOR = "minor"  # 轻微 - 无人员伤害，轻微财产损失
    MODERATE = "moderate"  # 中等 - 轻伤或中等财产损失
    SERIOUS = "serious"  # 严重 - 重伤或重大财产损失
    CRITICAL = "critical"  # 危急 - 生命危险或巨大损失


class ImpactType(Enum):
    """碰撞类型"""
    FRONTAL = "frontal"  # 正面碰撞
    REAR = "rear"  # 追尾
    SIDE = "side"  # 侧面碰撞
    ROLLOVER = "rollover"  # 侧翻
    PEDESTRIAN = "pedestrian"  # 撞人
    OBJECT = "object"  # 撞物
    MULTI = "multi"  # 多点碰撞


class LocationType(Enum):
    """位置类型"""
    WAREHOUSE = "warehouse"  # 仓库内
    LOADING_DOCK = "loading_dock"  # 装卸区
    AISLE = "aisle"  # 通道
    INTERSECTION = "intersection"  # 交叉口
    RAMP = "ramp"  # 坡道
    OUTDOOR = "outdoor"  # 室外
    PARKING = "parking"  # 停车区


class TimeOfDay(Enum):
    """时段"""
    MORNING = "morning"  # 早班 6:00-14:00
    AFTERNOON = "afternoon"  # 中班 14:00-22:00
    NIGHT = "night"  # 夜班 22:00-6:00


@dataclass
class CollisionLabel:
    """碰撞事件标签"""
    # 基本信息
    event_id: str
    timestamp: datetime
    location: str
    location_type: LocationType

    # 碰撞分类
    primary_cause_code: str  # 主要原因代码
    secondary_cause_codes: List[str] = field(default_factory=list)  # 次要原因
    impact_type: ImpactType = ImpactType.FRONTAL
    severity: SeverityLevel = SeverityLevel.MINOR

    # 环境因素
    weather_condition: Optional[str] = None  # 天气状况
    lighting_condition: str = "normal"  # 照明条件
    floor_condition: str = "dry"  # 地面状况
    time_of_day: Optional[TimeOfDay] = None

    # 叉车信息
    forklift_id: str = ""
    forklift_speed: Optional[float] = None  # km/h
    forklift_load: Optional[float] = None  # kg
    forklift_load_height: Optional[float] = None  # m

    # 操作员信息
    operator_id: str = ""
    operator_experience: Optional[int] = None  # 工作年限
    operator_shift_hours: Optional[float] = None  # 当班时长

    # 受影响对象
    affected_objects: List[str] = field(default_factory=list)  # 受影响的物体/人员
    injury_count: int = 0  # 受伤人数
    property_damage: Optional[float] = None  # 财产损失（元）

    # 预防措施
    preventable: bool = True  # 是否可预防
    recommended_actions: List[str] = field(default_factory=list)  # 建议措施

    # 数据来源
    data_sources: List[str] = field(default_factory=list)  # 视频、传感器等
    confidence_score: float = 1.0  # 标注置信度 0-1

    # 审核信息
    labeled_by: str = ""  # 标注人员
    reviewed_by: Optional[str] = None  # 审核人员
    label_status: str = "pending"  # pending, approved, rejected

    # 附加信息
    notes: str = ""
    tags: List[str] = field(default_factory=list)


class LabelSchema:
    """标签体系管理"""

    @staticmethod
    def create_label(
        event_id: str,
        timestamp: datetime,
        location: str,
        location_type: LocationType,
        primary_cause_code: str,
        **kwargs
    ) -> CollisionLabel:
        """创建碰撞标签"""
        return CollisionLabel(
            event_id=event_id,
            timestamp=timestamp,
            location=location,
            location_type=location_type,
            primary_cause_code=primary_cause_code,
            **kwargs
        )

    @staticmethod
    def validate_label(label: CollisionLabel) -> tuple[bool, List[str]]:
        """验证标签完整性和合理性"""
        errors = []

        # 检查必填字段
        if not label.event_id:
            errors.append("缺少事件ID")
        if not label.primary_cause_code:
            errors.append("缺少主要原因代码")
        if not label.location:
            errors.append("缺少位置信息")

        # 检查数值范围
        if label.forklift_speed is not None and label.forklift_speed < 0:
            errors.append("叉车速度不能为负数")
        if label.confidence_score < 0 or label.confidence_score > 1:
            errors.append("置信度必须在0-1之间")
        if label.injury_count < 0:
            errors.append("受伤人数不能为负数")

        # 检查逻辑一致性
        if label.severity == SeverityLevel.CRITICAL and label.injury_count == 0:
            errors.append("危急级别事件应该有人员伤亡")
        if label.impact_type == ImpactType.PEDESTRIAN and label.injury_count == 0:
            errors.append("撞人事件应该记录受伤人数")

        return len(errors) == 0, errors

    @staticmethod
    def export_label(label: CollisionLabel) -> Dict:
        """导出标签为字典格式"""
        return {
            "event_id": label.event_id,
            "timestamp": label.timestamp.isoformat(),
            "location": label.location,
            "location_type": label.location_type.value,
            "primary_cause_code": label.primary_cause_code,
            "secondary_cause_codes": label.secondary_cause_codes,
            "impact_type": label.impact_type.value,
            "severity": label.severity.value,
            "weather_condition": label.weather_condition,
            "lighting_condition": label.lighting_condition,
            "floor_condition": label.floor_condition,
            "time_of_day": label.time_of_day.value if label.time_of_day else None,
            "forklift_id": label.forklift_id,
            "forklift_speed": label.forklift_speed,
            "forklift_load": label.forklift_load,
            "forklift_load_height": label.forklift_load_height,
            "operator_id": label.operator_id,
            "operator_experience": label.operator_experience,
            "operator_shift_hours": label.operator_shift_hours,
            "affected_objects": label.affected_objects,
            "injury_count": label.injury_count,
            "property_damage": label.property_damage,
            "preventable": label.preventable,
            "recommended_actions": label.recommended_actions,
            "data_sources": label.data_sources,
            "confidence_score": label.confidence_score,
            "labeled_by": label.labeled_by,
            "reviewed_by": label.reviewed_by,
            "label_status": label.label_status,
            "notes": label.notes,
            "tags": label.tags
        }

    @staticmethod
    def import_label(data: Dict) -> CollisionLabel:
        """从字典导入标签"""
        return CollisionLabel(
            event_id=data["event_id"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            location=data["location"],
            location_type=LocationType(data["location_type"]),
            primary_cause_code=data["primary_cause_code"],
            secondary_cause_codes=data.get("secondary_cause_codes", []),
            impact_type=ImpactType(data.get("impact_type", "frontal")),
            severity=SeverityLevel(data.get("severity", "minor")),
            weather_condition=data.get("weather_condition"),
            lighting_condition=data.get("lighting_condition", "normal"),
            floor_condition=data.get("floor_condition", "dry"),
            time_of_day=TimeOfDay(data["time_of_day"]) if data.get("time_of_day") else None,
            forklift_id=data.get("forklift_id", ""),
            forklift_speed=data.get("forklift_speed"),
            forklift_load=data.get("forklift_load"),
            forklift_load_height=data.get("forklift_load_height"),
            operator_id=data.get("operator_id", ""),
            operator_experience=data.get("operator_experience"),
            operator_shift_hours=data.get("operator_shift_hours"),
            affected_objects=data.get("affected_objects", []),
            injury_count=data.get("injury_count", 0),
            property_damage=data.get("property_damage"),
            preventable=data.get("preventable", True),
            recommended_actions=data.get("recommended_actions", []),
            data_sources=data.get("data_sources", []),
            confidence_score=data.get("confidence_score", 1.0),
            labeled_by=data.get("labeled_by", ""),
            reviewed_by=data.get("reviewed_by"),
            label_status=data.get("label_status", "pending"),
            notes=data.get("notes", ""),
            tags=data.get("tags", [])
        )


if __name__ == "__main__":
    # 示例使用
    label = LabelSchema.create_label(
        event_id="COL-2026-001",
        timestamp=datetime.now(),
        location="仓库A-通道3",
        location_type=LocationType.AISLE,
        primary_cause_code="SPD001",
        secondary_cause_codes=["VIS002"],
        impact_type=ImpactType.OBJECT,
        severity=SeverityLevel.MODERATE,
        forklift_speed=15.5,
        operator_id="OP-123",
        labeled_by="analyst-01"
    )

    # 验证标签
    is_valid, errors = LabelSchema.validate_label(label)
    print(f"标签验证: {'通过' if is_valid else '失败'}")
    if errors:
        print("错误:", errors)

    # 导出标签
    label_dict = LabelSchema.export_label(label)
    print("\n导出的标签:")
    for key, value in label_dict.items():
        print(f"  {key}: {value}")
