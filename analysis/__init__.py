"""
碰撞原因分析与标签体系模块
"""

__version__ = "1.0.0"
__author__ = "Forklift Safety Team"

from .taxonomy.collision_taxonomy import CollisionTaxonomy, CollisionCategory
from .taxonomy.label_schema import LabelSchema, CollisionLabel, SeverityLevel
from .fusion.multimodal_fusion import MultimodalFusion, FusedData
from .root_cause.decision_tree_analyzer import DecisionTreeAnalyzer
from .root_cause.rule_engine import RuleEngine
from .risk_assessment.risk_model import RiskModel, RiskAssessment
from .report_generator.report_generator import ReportGenerator

__all__ = [
    "CollisionTaxonomy",
    "CollisionCategory",
    "LabelSchema",
    "CollisionLabel",
    "SeverityLevel",
    "MultimodalFusion",
    "FusedData",
    "DecisionTreeAnalyzer",
    "RuleEngine",
    "RiskModel",
    "RiskAssessment",
    "ReportGenerator",
]
