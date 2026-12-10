"""
Multimodal Fusion Module
多模态数据融合模块

包含：
1. Transformer-based Multimodal Fusion - 基于Transformer的多模态融合
2. Temporal Alignment - 时间对齐
3. Missing Modality Robustness - 缺失模态鲁棒性处理
4. Integrated System - 完整系统集成
"""

from .transformer_fusion import (
    TransformerMultimodalFusion,
    MultimodalInput,
    FusionOutput,
    VideoFeatureExtractor,
    SensorFeatureEncoder,
    EnvironmentEncoder,
    CrossModalAttention,
    DynamicWeightLearner
)

from .temporal_alignment import (
    TemporalAligner,
    MultiRateTemporalFusion,
    AdaptiveSamplingModule
)

from .missing_modality import (
    ModalityDropout,
    ModalityImputation,
    ModalityConfidenceEstimator,
    RobustMultimodalFusion,
    ModalityMaskGenerator
)

from .integrated_system import (
    IntegratedMultimodalSystem,
    SystemConfig,
    create_system,
    load_pretrained_system
)

from .training_pipeline import (
    MultimodalCollisionDataset,
    MultimodalTrainer,
    MultimodalInference,
    FocalLoss
)

__all__ = [
    # Core fusion
    'TransformerMultimodalFusion',
    'MultimodalInput',
    'FusionOutput',
    'VideoFeatureExtractor',
    'SensorFeatureEncoder',
    'EnvironmentEncoder',
    'CrossModalAttention',
    'DynamicWeightLearner',

    # Temporal alignment
    'TemporalAligner',
    'MultiRateTemporalFusion',
    'AdaptiveSamplingModule',

    # Missing modality
    'ModalityDropout',
    'ModalityImputation',
    'ModalityConfidenceEstimator',
    'RobustMultimodalFusion',
    'ModalityMaskGenerator',

    # Integrated system
    'IntegratedMultimodalSystem',
    'SystemConfig',
    'create_system',
    'load_pretrained_system',

    # Training
    'MultimodalCollisionDataset',
    'MultimodalTrainer',
    'MultimodalInference',
    'FocalLoss'
]

__version__ = '1.0.0'
