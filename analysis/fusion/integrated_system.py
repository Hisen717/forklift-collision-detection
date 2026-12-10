"""
完整的多模态融合系统集成
Complete Multimodal Fusion System Integration
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .transformer_fusion import (
    TransformerMultimodalFusion,
    MultimodalInput,
    FusionOutput
)
from .temporal_alignment import (
    TemporalAligner,
    MultiRateTemporalFusion,
    AdaptiveSamplingModule
)
from .missing_modality import (
    RobustMultimodalFusion,
    ModalityDropout,
    ModalityImputation
)


@dataclass
class SystemConfig:
    """系统配置"""
    # 模型参数
    d_model: int = 256
    num_heads: int = 8
    num_fusion_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1

    # 输入维度
    video_input_channels: int = 3
    sensor_input_dim: int = 10
    env_input_dim: int = 8

    # 时序参数
    video_fps: int = 30
    sensor_hz: int = 100
    target_fps: int = 30
    temporal_length: int = 16

    # 鲁棒性参数
    modality_dropout_prob: float = 0.3
    enable_imputation: bool = True

    # 输出参数
    num_risk_classes: int = 5


class IntegratedMultimodalSystem(nn.Module):
    """
    集成多模态融合系统

    完整功能：
    1. 视频、传感器、环境数据的特征提取
    2. 时间对齐（处理不同采样率）
    3. 跨模态注意力融合
    4. 动态权重学习
    5. 缺失模态鲁棒性处理
    6. 碰撞检测和风险评估
    """

    def __init__(self, config: SystemConfig):
        super().__init__()

        self.config = config

        # 1. 核心Transformer融合模型
        self.transformer_fusion = TransformerMultimodalFusion(
            video_input_channels=config.video_input_channels,
            sensor_input_dim=config.sensor_input_dim,
            env_input_dim=config.env_input_dim,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_fusion_layers=config.num_fusion_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        )

        # 2. 时间对齐模块
        self.temporal_fusion = MultiRateTemporalFusion(
            d_model=config.d_model,
            video_fps=config.video_fps,
            sensor_hz=config.sensor_hz,
            target_fps=config.target_fps,
            alignment_method='attention'
        )

        # 3. 自适应采样模块
        self.adaptive_sampler = AdaptiveSamplingModule(
            d_model=config.d_model,
            min_samples=8,
            max_samples=config.temporal_length
        )

        # 4. 缺失模态处理
        self.modality_dropout = ModalityDropout(config.modality_dropout_prob)
        self.modality_imputation = ModalityImputation(
            d_model=config.d_model,
            num_modalities=3
        )

        # 5. 鲁棒融合模块
        self.robust_fusion = RobustMultimodalFusion(
            d_model=config.d_model,
            num_modalities=3,
            dropout_prob=config.modality_dropout_prob
        )

    def forward(
        self,
        video: Optional[torch.Tensor] = None,
        sensor: Optional[torch.Tensor] = None,
        env: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        sensor_mask: Optional[torch.Tensor] = None,
        video_timestamps: Optional[torch.Tensor] = None,
        sensor_timestamps: Optional[torch.Tensor] = None,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        完整的前向传播

        Args:
            video: [B, C, T, H, W] - 视频输入
            sensor: [B, T, D_s] - 传感器输入
            env: [B, D_e] - 环境输入
            video_mask: [B, T] - 视频掩码
            sensor_mask: [B, T] - 传感器掩码
            video_timestamps: [B, T] - 视频时间戳
            sensor_timestamps: [B, T] - 传感器时间戳
            training: bool - 训练模式

        Returns:
            output: {
                'collision_prob': [B, 1],
                'risk_level': [B, num_classes],
                'fusion_weights': dict,
                'attention_maps': dict,
                'fused_features': [B, D],
                'confidences': dict,
                'imputed_modalities': list
            }
        """
        # 准备多模态输入
        inputs = MultimodalInput(
            video_features=video,
            sensor_features=sensor,
            env_features=env,
            video_mask=video_mask,
            sensor_mask=sensor_mask,
            timestamps=video_timestamps
        )

        # 训练时应用模态Dropout
        if training and self.config.modality_dropout_prob > 0:
            modality_dict = {
                'video': video,
                'sensor': sensor,
                'env': env
            }
            dropped = self.modality_dropout(modality_dict, training=True)
            inputs.video_features = dropped['video']
            inputs.sensor_features = dropped['sensor']
            inputs.env_features = dropped['env']

        # 识别缺失模态
        missing_modalities = []
        if inputs.video_features is None:
            missing_modalities.append('video')
        if inputs.sensor_features is None:
            missing_modalities.append('sensor')
        if inputs.env_features is None:
            missing_modalities.append('env')

        # 插补缺失模态（如果启用）
        if missing_modalities and self.config.enable_imputation:
            modality_dict = {
                'video': inputs.video_features,
                'sensor': inputs.sensor_features,
                'env': inputs.env_features
            }
            imputed = self.modality_imputation(modality_dict, missing_modalities)
            inputs.video_features = imputed['video']
            inputs.sensor_features = imputed['sensor']
            inputs.env_features = imputed['env']

        # Transformer融合
        fusion_output = self.transformer_fusion(inputs)

        # 鲁棒融合（评估置信度）
        modality_features = {}
        if inputs.video_features is not None:
            # 从视频编码器提取特征
            modality_features['video'] = self.transformer_fusion.video_encoder(
                inputs.video_features
            )
        if inputs.sensor_features is not None:
            modality_features['sensor'] = self.transformer_fusion.sensor_encoder(
                inputs.sensor_features
            )
        if inputs.env_features is not None:
            modality_features['env'] = self.transformer_fusion.env_encoder(
                inputs.env_features
            )

        robust_output = self.robust_fusion(modality_features, training=training)

        # 整合输出
        return {
            'collision_prob': fusion_output.collision_prob,
            'risk_level': fusion_output.risk_level,
            'fusion_weights': fusion_output.fusion_weights,
            'attention_maps': fusion_output.attention_maps,
            'fused_features': fusion_output.fused_features,
            'confidences': robust_output['confidences'],
            'imputed_modalities': missing_modalities
        }

    def inference(
        self,
        video: Optional[torch.Tensor] = None,
        sensor: Optional[torch.Tensor] = None,
        env: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        sensor_mask: Optional[torch.Tensor] = None
    ) -> Dict:
        """
        推理接口（简化版）

        Returns:
            result: {
                'collision_detected': bool,
                'collision_probability': float,
                'risk_level': str,
                'risk_scores': dict,
                'modality_weights': dict,
                'confidence': float,
                'missing_modalities': list
            }
        """
        self.eval()

        with torch.no_grad():
            output = self.forward(
                video=video,
                sensor=sensor,
                env=env,
                video_mask=video_mask,
                sensor_mask=sensor_mask,
                training=False
            )

        # 处理输出
        collision_prob = output['collision_prob'][0, 0].cpu().item()
        risk_probs = torch.softmax(output['risk_level'][0], dim=0).cpu().numpy()

        risk_labels = ['minimal', 'low', 'medium', 'high', 'critical']
        risk_level = risk_labels[risk_probs.argmax()]

        risk_scores = {
            label: float(prob)
            for label, prob in zip(risk_labels, risk_probs)
        }

        modality_weights = {
            k: v[0].cpu().item()
            for k, v in output['fusion_weights'].items()
        }

        # 计算整体置信度
        if output['confidences']:
            confidence_values = [
                conf[0, 0].cpu().item()
                for conf in output['confidences'].values()
            ]
            overall_confidence = sum(confidence_values) / len(confidence_values)
        else:
            overall_confidence = 0.5

        return {
            'collision_detected': collision_prob > 0.5,
            'collision_probability': collision_prob,
            'risk_level': risk_level,
            'risk_scores': risk_scores,
            'modality_weights': modality_weights,
            'confidence': overall_confidence,
            'missing_modalities': output['imputed_modalities']
        }


def create_system(config: Optional[SystemConfig] = None) -> IntegratedMultimodalSystem:
    """创建集成系统的工厂函数"""
    if config is None:
        config = SystemConfig()

    system = IntegratedMultimodalSystem(config)
    return system


def load_pretrained_system(
    checkpoint_path: str,
    config: Optional[SystemConfig] = None,
    device: torch.device = None
) -> IntegratedMultimodalSystem:
    """加载预训练系统"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if config is None:
        config = SystemConfig()

    system = create_system(config)

    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=device)
    system.load_state_dict(checkpoint['model_state_dict'])
    system.to(device)
    system.eval()

    return system


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    print("="*60)
    print("Integrated Multimodal Fusion System")
    print("="*60)

    # 创建系统
    config = SystemConfig(
        d_model=256,
        num_heads=8,
        num_fusion_layers=3,
        video_fps=30,
        sensor_hz=100,
        target_fps=30,
        temporal_length=16
    )

    system = create_system(config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = system.to(device)

    # 统计参数
    total_params = sum(p.numel() for p in system.parameters())
    trainable_params = sum(p.numel() for p in system.parameters() if p.requires_grad)

    logger.info(f"\nModel Statistics:")
    logger.info(f"  Total parameters: {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")
    logger.info(f"  Model size: {total_params * 4 / 1024 / 1024:.2f} MB (FP32)")

    # 测试完整流程
    batch_size = 4

    # 场景1: 所有模态都存在
    logger.info("\n" + "="*60)
    logger.info("Test 1: All modalities available")
    logger.info("="*60)

    video = torch.randn(batch_size, 3, 16, 224, 224).to(device)
    sensor = torch.randn(batch_size, 16, 10).to(device)
    env = torch.randn(batch_size, 8).to(device)

    result1 = system.inference(video=video, sensor=sensor, env=env)

    logger.info(f"Collision detected: {result1['collision_detected']}")
    logger.info(f"Collision probability: {result1['collision_probability']:.4f}")
    logger.info(f"Risk level: {result1['risk_level']}")
    logger.info(f"Modality weights: {result1['modality_weights']}")
    logger.info(f"Confidence: {result1['confidence']:.4f}")

    # 场景2: 缺失视频模态
    logger.info("\n" + "="*60)
    logger.info("Test 2: Missing video modality")
    logger.info("="*60)

    result2 = system.inference(video=None, sensor=sensor, env=env)

    logger.info(f"Collision detected: {result2['collision_detected']}")
    logger.info(f"Collision probability: {result2['collision_probability']:.4f}")
    logger.info(f"Risk level: {result2['risk_level']}")
    logger.info(f"Missing modalities: {result2['missing_modalities']}")
    logger.info(f"Confidence: {result2['confidence']:.4f}")

    # 场景3: 只有环境数据
    logger.info("\n" + "="*60)
    logger.info("Test 3: Only environment data")
    logger.info("="*60)

    result3 = system.inference(video=None, sensor=None, env=env)

    logger.info(f"Collision detected: {result3['collision_detected']}")
    logger.info(f"Collision probability: {result3['collision_probability']:.4f}")
    logger.info(f"Risk level: {result3['risk_level']}")
    logger.info(f"Missing modalities: {result3['missing_modalities']}")
    logger.info(f"Confidence: {result3['confidence']:.4f}")

    print("\n" + "="*60)
    print("System integration test completed!")
    print("="*60)
