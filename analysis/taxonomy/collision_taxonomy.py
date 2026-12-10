"""
碰撞原因分类体系定义
定义叉车碰撞的各种原因类别和子类别
"""
from enum import Enum
from typing import List, Dict, Optional
from dataclasses import dataclass


class CollisionCategory(Enum):
    """碰撞主要类别"""
    VISIBILITY = "visibility"  # 视野/盲区问题
    SPEED = "speed"  # 速度相关
    PEDESTRIAN = "pedestrian"  # 行人相关
    CARGO = "cargo"  # 货物相关
    ENVIRONMENT = "environment"  # 环境因素
    OPERATOR = "operator"  # 操作员因素
    EQUIPMENT = "equipment"  # 设备故障
    PROCEDURE = "procedure"  # 流程违规


@dataclass
class CollisionSubcategory:
    """碰撞子类别"""
    code: str
    name: str
    category: CollisionCategory
    description: str
    severity_weight: float  # 严重程度权重 0-1
    prevention_measures: List[str]


class CollisionTaxonomy:
    """碰撞原因分类体系"""

    SUBCATEGORIES = {
        # 视野/盲区问题
        "VIS001": CollisionSubcategory(
            code="VIS001",
            name="后方盲区",
            category=CollisionCategory.VISIBILITY,
            description="叉车后退时无法看到后方障碍物或人员",
            severity_weight=0.8,
            prevention_measures=[
                "安装后视摄像头",
                "使用倒车雷达",
                "要求观察员协助",
                "强制使用倒车警报"
            ]
        ),
        "VIS002": CollisionSubcategory(
            code="VIS002",
            name="货叉遮挡视线",
            category=CollisionCategory.VISIBILITY,
            description="货物过高或过大遮挡驾驶员视线",
            severity_weight=0.7,
            prevention_measures=[
                "倒车行驶",
                "降低货叉高度",
                "使用观察员",
                "安装前置摄像头"
            ]
        ),
        "VIS003": CollisionSubcategory(
            code="VIS003",
            name="转角盲区",
            category=CollisionCategory.VISIBILITY,
            description="在转角处无法看到对向来车或行人",
            severity_weight=0.75,
            prevention_measures=[
                "减速慢行",
                "安装转角镜",
                "鸣笛警示",
                "设置减速带"
            ]
        ),

        # 速度相关
        "SPD001": CollisionSubcategory(
            code="SPD001",
            name="超速行驶",
            category=CollisionCategory.SPEED,
            description="叉车行驶速度超过规定限速",
            severity_weight=0.9,
            prevention_measures=[
                "安装速度限制器",
                "实时速度监控",
                "超速警报",
                "驾驶员培训"
            ]
        ),
        "SPD002": CollisionSubcategory(
            code="SPD002",
            name="刹车不及时",
            category=CollisionCategory.SPEED,
            description="未能及时减速或停车",
            severity_weight=0.85,
            prevention_measures=[
                "定期检查刹车系统",
                "保持安全距离",
                "前方碰撞预警",
                "自动紧急制动"
            ]
        ),
        "SPD003": CollisionSubcategory(
            code="SPD003",
            name="转弯速度过快",
            category=CollisionCategory.SPEED,
            description="转弯时速度过快导致失控或侧翻",
            severity_weight=0.8,
            prevention_measures=[
                "转弯前减速",
                "倾斜角度监控",
                "转弯速度限制",
                "稳定性控制系统"
            ]
        ),

        # 行人相关
        "PED001": CollisionSubcategory(
            code="PED001",
            name="行人违规穿行",
            category=CollisionCategory.PEDESTRIAN,
            description="行人在非指定区域穿行",
            severity_weight=0.95,
            prevention_measures=[
                "设置行人通道",
                "地面标识",
                "行人检测系统",
                "安全培训"
            ]
        ),
        "PED002": CollisionSubcategory(
            code="PED002",
            name="行人未注意叉车",
            category=CollisionCategory.PEDESTRIAN,
            description="行人未注意到接近的叉车",
            severity_weight=0.9,
            prevention_measures=[
                "声光警报",
                "蓝光警示灯",
                "行人检测预警",
                "安全意识培训"
            ]
        ),

        # 货物相关
        "CAR001": CollisionSubcategory(
            code="CAR001",
            name="货物超载",
            category=CollisionCategory.CARGO,
            description="货物重量超过叉车额定载重",
            severity_weight=0.85,
            prevention_measures=[
                "称重检查",
                "载重监控",
                "超载警报",
                "操作员培训"
            ]
        ),
        "CAR002": CollisionSubcategory(
            code="CAR002",
            name="货物不稳",
            category=CollisionCategory.CARGO,
            description="货物堆放不稳或固定不当",
            severity_weight=0.75,
            prevention_measures=[
                "货物固定检查",
                "倾斜监控",
                "标准化装载流程",
                "使用防滑垫"
            ]
        ),
        "CAR003": CollisionSubcategory(
            code="CAR003",
            name="货叉高度不当",
            category=CollisionCategory.CARGO,
            description="货叉升降高度不符合安全规范",
            severity_weight=0.7,
            prevention_measures=[
                "高度限制器",
                "高度监控",
                "标准操作流程",
                "视觉辅助系统"
            ]
        ),

        # 环境因素
        "ENV001": CollisionSubcategory(
            code="ENV001",
            name="地面湿滑",
            category=CollisionCategory.ENVIRONMENT,
            description="地面潮湿、有油污或冰雪",
            severity_weight=0.8,
            prevention_measures=[
                "及时清理地面",
                "防滑处理",
                "减速行驶",
                "环境监测"
            ]
        ),
        "ENV002": CollisionSubcategory(
            code="ENV002",
            name="照明不足",
            category=CollisionCategory.ENVIRONMENT,
            description="工作区域照明不足影响视线",
            severity_weight=0.75,
            prevention_measures=[
                "增加照明设备",
                "叉车照明灯",
                "夜视系统",
                "反光标识"
            ]
        ),
        "ENV003": CollisionSubcategory(
            code="ENV003",
            name="通道狭窄",
            category=CollisionCategory.ENVIRONMENT,
            description="通道宽度不足导致碰撞风险",
            severity_weight=0.7,
            prevention_measures=[
                "拓宽通道",
                "单向通行",
                "通道标识",
                "防撞护栏"
            ]
        ),
        "ENV004": CollisionSubcategory(
            code="ENV004",
            name="障碍物遮挡",
            category=CollisionCategory.ENVIRONMENT,
            description="通道中有临时障碍物",
            severity_weight=0.65,
            prevention_measures=[
                "定期清理通道",
                "障碍物检测",
                "区域管理",
                "标识警示"
            ]
        ),

        # 操作员因素
        "OPR001": CollisionSubcategory(
            code="OPR001",
            name="疲劳驾驶",
            category=CollisionCategory.OPERATOR,
            description="操作员疲劳导致反应迟钝",
            severity_weight=0.9,
            prevention_measures=[
                "工作时间限制",
                "疲劳检测系统",
                "轮班制度",
                "休息提醒"
            ]
        ),
        "OPR002": CollisionSubcategory(
            code="OPR002",
            name="注意力分散",
            category=CollisionCategory.OPERATOR,
            description="操作员使用手机或分心",
            severity_weight=0.85,
            prevention_measures=[
                "禁止使用手机",
                "注意力监测",
                "安全培训",
                "行为监控"
            ]
        ),
        "OPR003": CollisionSubcategory(
            code="OPR003",
            name="操作不当",
            category=CollisionCategory.OPERATOR,
            description="违反操作规程或技能不足",
            severity_weight=0.8,
            prevention_measures=[
                "资格认证",
                "定期培训",
                "操作监督",
                "技能评估"
            ]
        ),
        "OPR004": CollisionSubcategory(
            code="OPR004",
            name="判断失误",
            category=CollisionCategory.OPERATOR,
            description="对距离、速度或情况判断错误",
            severity_weight=0.75,
            prevention_measures=[
                "辅助判断系统",
                "经验培训",
                "模拟训练",
                "决策支持"
            ]
        ),

        # 设备故障
        "EQP001": CollisionSubcategory(
            code="EQP001",
            name="刹车系统故障",
            category=CollisionCategory.EQUIPMENT,
            description="刹车失灵或效果不佳",
            severity_weight=0.95,
            prevention_measures=[
                "定期维护",
                "刹车检测",
                "预防性维修",
                "备用制动系统"
            ]
        ),
        "EQP002": CollisionSubcategory(
            code="EQP002",
            name="转向系统故障",
            category=CollisionCategory.EQUIPMENT,
            description="转向失灵或不灵敏",
            severity_weight=0.9,
            prevention_measures=[
                "定期检查",
                "转向测试",
                "液压系统维护",
                "故障预警"
            ]
        ),
        "EQP003": CollisionSubcategory(
            code="EQP003",
            name="传感器故障",
            category=CollisionCategory.EQUIPMENT,
            description="安全传感器失效",
            severity_weight=0.8,
            prevention_measures=[
                "传感器自检",
                "冗余设计",
                "定期校准",
                "故障报警"
            ]
        ),

        # 流程违规
        "PRO001": CollisionSubcategory(
            code="PRO001",
            name="未按规定路线行驶",
            category=CollisionCategory.PROCEDURE,
            description="不遵守指定行驶路线",
            severity_weight=0.7,
            prevention_measures=[
                "路线标识",
                "GPS追踪",
                "违规警报",
                "管理监督"
            ]
        ),
        "PRO002": CollisionSubcategory(
            code="PRO002",
            name="未进行安全检查",
            category=CollisionCategory.PROCEDURE,
            description="作业前未进行必要的安全检查",
            severity_weight=0.75,
            prevention_measures=[
                "检查清单",
                "电子签到",
                "强制检查流程",
                "监督审核"
            ]
        ),
        "PRO003": CollisionSubcategory(
            code="PRO003",
            name="违反交通规则",
            category=CollisionCategory.PROCEDURE,
            description="不遵守厂区交通规则",
            severity_weight=0.8,
            prevention_measures=[
                "规则培训",
                "标识系统",
                "违规处罚",
                "行为监控"
            ]
        ),
    }

    @classmethod
    def get_subcategory(cls, code: str) -> Optional[CollisionSubcategory]:
        """根据代码获取子类别"""
        return cls.SUBCATEGORIES.get(code)

    @classmethod
    def get_by_category(cls, category: CollisionCategory) -> List[CollisionSubcategory]:
        """获取某个主类别下的所有子类别"""
        return [
            subcat for subcat in cls.SUBCATEGORIES.values()
            if subcat.category == category
        ]

    @classmethod
    def get_all_categories(cls) -> List[CollisionCategory]:
        """获取所有主类别"""
        return list(CollisionCategory)

    @classmethod
    def search_by_keyword(cls, keyword: str) -> List[CollisionSubcategory]:
        """根据关键词搜索子类别"""
        keyword = keyword.lower()
        results = []
        for subcat in cls.SUBCATEGORIES.values():
            if (keyword in subcat.name.lower() or
                keyword in subcat.description.lower()):
                results.append(subcat)
        return results

    @classmethod
    def get_high_severity_categories(cls, threshold: float = 0.8) -> List[CollisionSubcategory]:
        """获取高严重程度的类别"""
        return [
            subcat for subcat in cls.SUBCATEGORIES.values()
            if subcat.severity_weight >= threshold
        ]

    @classmethod
    def export_taxonomy(cls) -> Dict:
        """导出完整的分类体系"""
        return {
            "categories": [cat.value for cat in CollisionCategory],
            "subcategories": {
                code: {
                    "code": subcat.code,
                    "name": subcat.name,
                    "category": subcat.category.value,
                    "description": subcat.description,
                    "severity_weight": subcat.severity_weight,
                    "prevention_measures": subcat.prevention_measures
                }
                for code, subcat in cls.SUBCATEGORIES.items()
            }
        }


if __name__ == "__main__":
    # 示例使用
    print("碰撞原因分类体系")
    print("=" * 50)

    # 获取所有主类别
    print("\n主类别:")
    for cat in CollisionTaxonomy.get_all_categories():
        print(f"  - {cat.value}")

    # 获取视野类别的所有子类别
    print("\n视野/盲区问题子类别:")
    for subcat in CollisionTaxonomy.get_by_category(CollisionCategory.VISIBILITY):
        print(f"  {subcat.code}: {subcat.name} (严重程度: {subcat.severity_weight})")

    # 获取高严重程度类别
    print("\n高严重程度类别 (>=0.85):")
    for subcat in CollisionTaxonomy.get_high_severity_categories(0.85):
        print(f"  {subcat.code}: {subcat.name} ({subcat.category.value})")

    # 搜索关键词
    print("\n搜索'超速':")
    for subcat in CollisionTaxonomy.search_by_keyword("超速"):
        print(f"  {subcat.code}: {subcat.name}")
