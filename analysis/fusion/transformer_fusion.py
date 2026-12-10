"""
Transformer-based Multimodal Fusion Architecture
基于Transformer的多模态融合架构，整合视频、传感器和环境数据

核心创新：
1. Cross-Modal Attention - 跨模态注意力机制
2. Dynamic Weight Learning - 动态权重自适应学习
3. Missing Modality Robustness - 缺失模态鲁棒性处理
4. Temporal Alignment - 时间对齐策略
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from einops import rearrange, repeat
from dataclasses import dataclass
import numpy as np


@dataclass
class MultimodalInput:
    """多模态输入数据结构"""
    video_features: Optional[torch.Tensor] = None  # [B, T, D_v]
    sensor_features: Optional[torch.Tensor] = None  # [B, T, D_s]
    env_features: Optional[torch.Tensor] = None     # [B, D_e]
    video_mask: Optional[torch.Tensor] = None       # [B, T]
    sensor_mask: Optional[torch.Tensor] = None      # [B, T]
    timestamps: Optional[torch.Tensor] = None       # [B, T]


@dataclass
class FusionOutput:
    """融合输出结果"""
    collision_prob: torch.Tensor           # [B, 1]
    risk_level: torch.Tensor               # [B, num_classes]
    fusion_weights: Dict[str, torch.Tensor]  # 各模态权重
    attention_maps: Dict[str, torch.Tensor]  # 注意力图
    fused_features: torch.Tensor           # [B, D]


class PositionalEncoding(nn.Module):
    """位置编码 - 用于时序信息"""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [seq_len, batch_size, d_model]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class VideoFeatureExtractor(nn.Module):
    """视频特征提取器 - 使用3D CNN或TimeSformer架构"""

    def __init__(
        self,
        input_channels: int = 3,
        temporal_depth: int = 16,
        hidden_dim: int = 512,
        output_dim: int = 256
    ):
        super().__init__()

        # 3D卷积层用于时空特征提取
        self.conv3d_1 = nn.Conv3d(input_channels, 64, kernel_size=(3, 7, 7),
                                   stride=(1, 2, 2), padding=(1, 3, 3))
        self.bn1 = nn.BatchNorm3d(64)

        self.conv3d_2 = nn.Conv3d(64, 128, kernel_size=(3, 3, 3),
                                   stride=(2, 2, 2), padding=(1, 1, 1))
        self.bn2 = nn.BatchNorm3d(128)

        self.conv3d_3 = nn.Conv3d(128, 256, kernel_size=(3, 3, 3),
                                   stride=(2, 2, 2), padding=(1, 1, 1))
        self.bn3 = nn.BatchNorm3d(256)

        # 自适应池化
        self.adaptive_pool = nn.AdaptiveAvgPool3d((temporal_depth, 1, 1))

        # 投影到输出维度
        self.projection = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T, H, W] - 视频输入
        Returns:
            features: [B, T, D] - 时序特征
        """
        # 3D卷积提取时空特征
        x = F.relu(self.bn1(self.conv3d_1(x)))
        x = F.relu(self.bn2(self.conv3d_2(x)))
        x = F.relu(self.bn3(self.conv3d_3(x)))

        # 自适应池化: [B, 256, T, 1, 1]
        x = self.adaptive_pool(x)

        # 重排维度: [B, T, 256]
        x = rearrange(x, 'b c t h w -> b t (c h w)')

        # 投影到输出维度: [B, T, D]
        x = self.projection(x)

        return x


class SensorFeatureEncoder(nn.Module):
    """传感器数据编码器 - 1D CNN处理时序传感器数据"""

    def __init__(
        self,
        input_dim: int = 10,  # 传感器通道数
        hidden_dim: int = 128,
        output_dim: int = 256,
        kernel_size: int = 5
    ):
        super().__init__()

        # 1D卷积层
        self.conv1d_1 = nn.Conv1d(input_dim, 64, kernel_size=kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv1d_2 = nn.Conv1d(64, 128, kernel_size=kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv1d_3 = nn.Conv1d(128, hidden_dim, kernel_size=kernel_size, padding=kernel_size//2)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        # 投影层
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D_in] - 传感器时序数据
        Returns:
            features: [B, T, D_out] - 编码后的特征
        """
        # 转换为1D卷积格式: [B, D_in, T]
        x = x.transpose(1, 2)

        # 1D卷积
        x = F.relu(self.bn1(self.conv1d_1(x)))
        x = F.relu(self.bn2(self.conv1d_2(x)))
        x = F.relu(self.bn3(self.conv1d_3(x)))

        # 转回: [B, T, D]
        x = x.transpose(1, 2)

        # 投影
        x = self.projection(x)

        return x


class EnvironmentEncoder(nn.Module):
    """环境数据编码器"""

    def __init__(
        self,
        input_dim: int = 8,  # 环境特征维度
        hidden_dim: int = 128,
        output_dim: int = 256
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, D_in] - 环境特征
        Returns:
            features: [B, D_out] - 编码后的特征
        """
        return self.encoder(x)


class CrossModalAttention(nn.Module):
    """跨模态注意力机制 - 核心创新点"""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()

        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads

        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        # Query, Key, Value投影
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [B, T_q, D]
            key: [B, T_k, D]
            value: [B, T_v, D]
            mask: [B, T_k] - 可选的mask
        Returns:
            output: [B, T_q, D]
            attention_weights: [B, num_heads, T_q, T_k]
        """
        batch_size = query.size(0)

        # 投影并分割为多头
        Q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, H, T_q, T_k]

        # 应用mask
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T_k]
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        # Softmax归一化
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        output = torch.matmul(attn_weights, V)  # [B, H, T_q, head_dim]

        # 合并多头
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.out_proj(output)

        return output, attn_weights


class ModalityFusionBlock(nn.Module):
    """模态融合块 - 使用Cross-Modal Attention"""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1
    ):
        super().__init__()

        # Cross-modal attention
        self.cross_attn = CrossModalAttention(d_model, num_heads, dropout)

        # Self-attention
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )

        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query_modality: torch.Tensor,
        context_modality: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query_modality: [B, T_q, D] - 查询模态
            context_modality: [B, T_c, D] - 上下文模态
            query_mask: [B, T_q]
            context_mask: [B, T_c]
        Returns:
            output: [B, T_q, D]
            attention_weights: [B, num_heads, T_q, T_c]
        """
        # Cross-modal attention
        cross_out, attn_weights = self.cross_attn(
            query_modality, context_modality, context_modality, context_mask
        )
        query_modality = self.norm1(query_modality + self.dropout(cross_out))

        # Self-attention
        self_out, _ = self.self_attn(query_modality, query_modality, query_modality,
                                      key_padding_mask=(query_mask == 0) if query_mask is not None else None)
        query_modality = self.norm2(query_modality + self.dropout(self_out))

        # Feed-forward
        ffn_out = self.ffn(query_modality)
        output = self.norm3(query_modality + self.dropout(ffn_out))

        return output, attn_weights


class DynamicWeightLearner(nn.Module):
    """动态权重学习模块 - 根据数据质量自适应调整模态权重"""

    def __init__(
        self,
        d_model: int = 256,
        num_modalities: int = 3
    ):
        super().__init__()

        self.num_modalities = num_modalities

        # 质量评估网络
        self.quality_estimator = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        # 权重生成网络
        self.weight_generator = nn.Sequential(
            nn.Linear(num_modalities, 64),
            nn.ReLU(),
            nn.Linear(64, num_modalities),
            nn.Softmax(dim=-1)
        )

    def forward(
        self,
        modality_features: List[torch.Tensor],
        modality_masks: List[Optional[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Args:
            modality_features: List of [B, T, D] or [B, D]
            modality_masks: List of [B, T] or None
        Returns:
            weights: [B, num_modalities]
        """
        batch_size = modality_features[0].size(0)
        quality_scores = []

        for i, (feat, mask) in enumerate(zip(modality_features, modality_masks)):
            if feat is None:
                # 缺失模态，质量为0
                quality_scores.append(torch.zeros(batch_size, 1, device=feat.device if feat is not None else 'cpu'))
            else:
                # 计算平均特征（考虑mask）
                if len(feat.shape) == 3:  # [B, T, D]
                    if mask is not None:
                        mask_expanded = mask.unsqueeze(-1)  # [B, T, 1]
                        feat_masked = feat * mask_expanded
                        feat_avg = feat_masked.sum(dim=1) / (mask.sum(dim=1, keepdim=True) + 1e-8)
                    else:
                        feat_avg = feat.mean(dim=1)
                else:  # [B, D]
                    feat_avg = feat

                # 评估质量
                quality = self.quality_estimator(feat_avg)  # [B, 1]
                quality_scores.append(quality)

        # 拼接质量分数
        quality_tensor = torch.cat(quality_scores, dim=-1)  # [B, num_modalities]

        # 生成自适应权重
        weights = self.weight_generator(quality_tensor)  # [B, num_modalities]

        return weights


class TransformerMultimodalFusion(nn.Module):
    """
    Transformer多模态融合网络

    架构特点：
    1. 独立的特征提取器（视频、传感器、环境）
    2. 跨模态注意力机制
    3. 动态权重自适应学习
    4. 缺失模态鲁棒性处理
    """

    def __init__(
        self,
        video_input_channels: int = 3,
        sensor_input_dim: int = 10,
        env_input_dim: int = 8,
        d_model: int = 256,
        num_heads: int = 8,
        num_fusion_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        num_risk_classes: int = 5
    ):
        super().__init__()

        self.d_model = d_model

        # 特征提取器
        self.video_encoder = VideoFeatureExtractor(
            input_channels=video_input_channels,
            output_dim=d_model
        )
        self.sensor_encoder = SensorFeatureEncoder(
            input_dim=sensor_input_dim,
            output_dim=d_model
        )
        self.env_encoder = EnvironmentEncoder(
            input_dim=env_input_dim,
            output_dim=d_model
        )

        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        # 模态融合层
        self.fusion_layers = nn.ModuleList([
            ModalityFusionBlock(d_model, num_heads, dim_feedforward, dropout)
            for _ in range(num_fusion_layers)
        ])

        # 动态权重学习
        self.weight_learner = DynamicWeightLearner(d_model, num_modalities=3)

        # 输出头
        self.collision_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        self.risk_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_risk_classes)
        )

    def forward(self, inputs: MultimodalInput) -> FusionOutput:
        """
        Args:
            inputs: MultimodalInput对象
        Returns:
            FusionOutput对象
        """
        device = next(self.parameters()).device
        batch_size = (inputs.video_features.size(0) if inputs.video_features is not None
                     else inputs.sensor_features.size(0) if inputs.sensor_features is not None
                     else inputs.env_features.size(0))

        # 1. 特征提取
        video_feat = None
        sensor_feat = None
        env_feat = None

        if inputs.video_features is not None:
            video_feat = self.video_encoder(inputs.video_features)  # [B, T, D]

        if inputs.sensor_features is not None:
            sensor_feat = self.sensor_encoder(inputs.sensor_features)  # [B, T, D]

        if inputs.env_features is not None:
            env_feat = self.env_encoder(inputs.env_features)  # [B, D]
            env_feat = env_feat.unsqueeze(1)  # [B, 1, D]

        # 2. 跨模态融合
        attention_maps = {}

        # 视频-传感器融合
        if video_feat is not None and sensor_feat is not None:
            for i, fusion_layer in enumerate(self.fusion_layers):
                video_feat, attn_v2s = fusion_layer(
                    video_feat, sensor_feat,
                    inputs.video_mask, inputs.sensor_mask
                )
                sensor_feat, attn_s2v = fusion_layer(
                    sensor_feat, video_feat,
                    inputs.sensor_mask, inputs.video_mask
                )
                attention_maps[f'video_to_sensor_layer{i}'] = attn_v2s
                attention_maps[f'sensor_to_video_layer{i}'] = attn_s2v

        # 环境信息融合
        if env_feat is not None:
            if video_feat is not None:
                video_feat, attn_v2e = self.fusion_layers[0](
                    video_feat, env_feat, inputs.video_mask, None
                )
                attention_maps['video_to_env'] = attn_v2e

            if sensor_feat is not None:
                sensor_feat, attn_s2e = self.fusion_layers[0](
                    sensor_feat, env_feat, inputs.sensor_mask, None
                )
                attention_maps['sensor_to_env'] = attn_s2e

        # 3. 动态权重学习
        modality_features = [video_feat, sensor_feat, env_feat]
        modality_masks = [inputs.video_mask, inputs.sensor_mask, None]

        fusion_weights = self.weight_learner(modality_features, modality_masks)  # [B, 3]

        # 4. 加权融合
        fused_features = torch.zeros(batch_size, self.d_model, device=device)

        if video_feat is not None:
            video_pooled = video_feat.mean(dim=1)  # [B, D]
            fused_features += fusion_weights[:, 0:1] * video_pooled

        if sensor_feat is not None:
            sensor_pooled = sensor_feat.mean(dim=1)  # [B, D]
            fused_features += fusion_weights[:, 1:2] * sensor_pooled

        if env_feat is not None:
            env_pooled = env_feat.squeeze(1)  # [B, D]
            fused_features += fusion_weights[:, 2:3] * env_pooled

        # 5. 预测输出
        collision_prob = self.collision_head(fused_features)  # [B, 1]
        risk_level = self.risk_head(fused_features)  # [B, num_classes]

        return FusionOutput(
            collision_prob=collision_prob,
            risk_level=risk_level,
            fusion_weights={
                'video': fusion_weights[:, 0],
                'sensor': fusion_weights[:, 1],
                'environment': fusion_weights[:, 2]
            },
            attention_maps=attention_maps,
            fused_features=fused_features
        )


if __name__ == "__main__":
    # 测试代码
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建模型
    model = TransformerMultimodalFusion(
        video_input_channels=3,
        sensor_input_dim=10,
        env_input_dim=8,
        d_model=256,
        num_heads=8,
        num_fusion_layers=3
    ).to(device)

    # 模拟输入数据
    batch_size = 4
    temporal_len = 16

    inputs = MultimodalInput(
        video_features=torch.randn(batch_size, 3, temporal_len, 224, 224).to(device),
        sensor_features=torch.randn(batch_size, temporal_len, 10).to(device),
        env_features=torch.randn(batch_size, 8).to(device),
        video_mask=torch.ones(batch_size, temporal_len).to(device),
        sensor_mask=torch.ones(batch_size, temporal_len).to(device)
    )

    # 前向传播
    outputs = model(inputs)

    print("=" * 60)
    print("Transformer Multimodal Fusion Model Test")
    print("=" * 60)
    print(f"Collision Probability: {outputs.collision_prob.shape}")
    print(f"Risk Level: {outputs.risk_level.shape}")
    print(f"Fused Features: {outputs.fused_features.shape}")
    print(f"\nFusion Weights:")
    for modality, weight in outputs.fusion_weights.items():
        print(f"  {modality}: {weight.mean().item():.4f}")
    print(f"\nAttention Maps: {len(outputs.attention_maps)} layers")
    print("=" * 60)
