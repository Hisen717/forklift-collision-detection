"""
Few-Shot Learning Framework for Collision Type Recognition
支持对比学习和快速适应的少样本学习框架
"""

from .contrastive_learning import SimCLRFramework, MoCoV3Framework
from .prototypical_networks import PrototypicalNetwork
from .meta_learning import MAMLOptimizer, ReptileOptimizer
from .data_augmentation import MultiModalAugmentation
from .fast_adaptation import FastAdaptationModule

__all__ = [
    'SimCLRFramework',
    'MoCoV3Framework',
    'PrototypicalNetwork',
    'MAMLOptimizer',
    'ReptileOptimizer',
    'MultiModalAugmentation',
    'FastAdaptationModule'
]
