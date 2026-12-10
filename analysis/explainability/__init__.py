"""
Explainable AI (XAI) Module
Provides interpretability and visualization for collision detection decisions
"""

from .gradcam import GradCAMPlusPlus, generate_attention_heatmap, MultiModalGradCAM
from .shap_analyzer import SHAPAnalyzer, FeatureImportance, MultiModalSHAPAnalyzer
from .temporal_attention import TemporalAttentionVisualizer
from .decision_tracker import DecisionPathTracker, DecisionNode
from .nlg_explainer import NaturalLanguageExplainer, Explanation
from .visualizer import ExplainabilityVisualizer
from .api import ExplainabilityAPI, create_explainability_api

__all__ = [
    'GradCAMPlusPlus',
    'generate_attention_heatmap',
    'MultiModalGradCAM',
    'SHAPAnalyzer',
    'FeatureImportance',
    'MultiModalSHAPAnalyzer',
    'TemporalAttentionVisualizer',
    'DecisionPathTracker',
    'DecisionNode',
    'NaturalLanguageExplainer',
    'Explanation',
    'ExplainabilityVisualizer',
    'ExplainabilityAPI',
    'create_explainability_api'
]
