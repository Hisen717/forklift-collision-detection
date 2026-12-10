"""
Baseline Methods for Multimodal Fusion Comparison
对比基线方法实现：MMFormer、MBT、SimpleFusion

用于公平对比实验，评估本文提出的跨模态注意力+动态权重学习方法的性能优势
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class BaselineOutput:
    """基线方法输出结构"""
    collision_prob: torch.Tensor      # [B, 1]
    risk_level: torch.Tensor          # [B, num_classes]
    fused_features: torch.Tensor      # [B, D]
    attention_maps: Optional[Dict[str, torch.Tensor]] = None


class SimpleFusion(nn.Module):
    """
    Simple Fusion Baseline - 最简单的基线方法

    方法：直接拼接所有模态特征 + MLP分类器
    优点：简单高效，计算复杂度低
    缺点：无法建模模态间交互，对缺失模态不鲁棒
    """

    def __init__(
        self,
        video_dim: int = 256,
        sensor_dim: int = 256,
        env_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        num_risk_classes: int = 5
    ):
        super().__init__()

        self.video_dim = video_dim
        self.sensor_dim = sensor_dim
        self.env_dim = env_dim

        # 总输入维度
        total_dim = video_dim + sensor_dim + env_dim

        # MLP分类器
        self.fusion_mlp = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 输出头
        self.collision_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, 64),
            nn.ReLU(),
            nn.Linear(64, num_risk_classes)
        )

    def forward(
        self,
        video_features: Optional[torch.Tensor] = None,  # [B, T, D]
        sensor_features: Optional[torch.Tensor] = None,  # [B, T, D]
        env_features: Optional[torch.Tensor] = None      # [B, D]
    ) -> BaselineOutput:
        """
        Args:
            video_features: [B, T, D_v] 视频特征
            sensor_features: [B, T, D_s] 传感器特征
            env_features: [B, D_e] 环境特征
        """
        batch_size = (video_features.size(0) if video_features is not None
                     else sensor_features.size(0) if sensor_features is not None
                     else env_features.size(0))
        device = next(self.parameters()).device

        # 池化时序特征
        features_list = []

        if video_features is not None:
            video_pooled = video_features.mean(dim=1)  # [B, D]
            features_list.append(video_pooled)
        else:
            features_list.append(torch.zeros(batch_size, self.video_dim, device=device))

        if sensor_features is not None:
            sensor_pooled = sensor_features.mean(dim=1)  # [B, D]
            features_list.append(sensor_pooled)
        else:
            features_list.append(torch.zeros(batch_size, self.sensor_dim, device=device))

        if env_features is not None:
            features_list.append(env_features)
        else:
            features_list.append(torch.zeros(batch_size, self.env_dim, device=device))

        # 拼接所有特征
        fused = torch.cat(features_list, dim=-1)  # [B, total_dim]

        # MLP融合
        fused_features = self.fusion_mlp(fused)  # [B, hidden_dim//2]

        # 预测
        collision_prob = self.collision_head(fused_features)
        risk_level = self.risk_head(fused_features)

        return BaselineOutput(
            collision_prob=collision_prob,
            risk_level=risk_level,
            fused_features=fused_features
        )


class MMFormer(nn.Module):
    """
    MMFormer (Multimodal Transformer) Baseline

    方法：标准Transformer编码器 + 跨模态自注意力
    参考：Tsai et al. "Multimodal Transformer for Unaligned Multimodal Language Sequences"

    核心思想：
    - 将所有模态token拼接成一个序列
    - 使用标准Transformer进行全局自注意力
    - 通过位置编码区分不同模态
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        num_risk_classes: int = 5
    ):
        super().__init__()

        self.d_model = d_model

        # 模态类型嵌入（用于区分不同模态）
        self.modality_embeddings = nn.Parameter(torch.randn(3, d_model))  # video, sensor, env

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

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

    def forward(
        self,
        video_features: Optional[torch.Tensor] = None,  # [B, T_v, D]
        sensor_features: Optional[torch.Tensor] = None,  # [B, T_s, D]
        env_features: Optional[torch.Tensor] = None      # [B, D]
    ) -> BaselineOutput:
        """
        Args:
            video_features: [B, T_v, D] 视频特征
            sensor_features: [B, T_s, D] 传感器特征
            env_features: [B, D] 环境特征
        """
        batch_size = (video_features.size(0) if video_features is not None
                     else sensor_features.size(0) if sensor_features is not None
                     else env_features.size(0))
        device = next(self.parameters()).device

        # 收集所有模态token
        all_tokens = []

        if video_features is not None:
            # 添加模态类型嵌入
            video_tokens = video_features + self.modality_embeddings[0].unsqueeze(0).unsqueeze(0)
            all_tokens.append(video_tokens)

        if sensor_features is not None:
            sensor_tokens = sensor_features + self.modality_embeddings[1].unsqueeze(0).unsqueeze(0)
            all_tokens.append(sensor_tokens)

        if env_features is not None:
            env_tokens = env_features.unsqueeze(1) + self.modality_embeddings[2].unsqueeze(0).unsqueeze(0)
            all_tokens.append(env_tokens)

        # 拼接所有token: [B, T_total, D]
        if len(all_tokens) == 0:
            raise ValueError("At least one modality must be provided")

        combined_tokens = torch.cat(all_tokens, dim=1)

        # Transformer编码
        encoded = self.transformer_encoder(combined_tokens)  # [B, T_total, D]

        # 使用第一个token作为全局表示（类似BERT的[CLS] token）
        fused_features = encoded[:, 0, :]  # [B, D]

        # 预测
        collision_prob = self.collision_head(fused_features)
        risk_level = self.risk_head(fused_features)

        return BaselineOutput(
            collision_prob=collision_prob,
            risk_level=risk_level,
            fused_features=fused_features
        )


class MBT(nn.Module):
    """
    MBT (Multimodal Bottleneck Transformer) Baseline

    方法：瓶颈Token机制，减少计算复杂度
    参考：Nagrani et al. "Attention Bottlenecks for Multimodal Fusion"

    核心思想：
    - 使用少量可学习的瓶颈token
    - 瓶颈token通过交叉注意力从各模态提取信息
    - 大幅降低计算复杂度（O(N*B) vs O(N^2)）
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        num_bottleneck_tokens: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        num_risk_classes: int = 5
    ):
        super().__init__()

        self.d_model = d_model
        self.num_bottleneck_tokens = num_bottleneck_tokens

        # 可学习的瓶颈token
        self.bottleneck_tokens = nn.Parameter(torch.randn(1, num_bottleneck_tokens, d_model))

        # 交叉注意力层（瓶颈token作为query，模态特征作为key/value）
        self.cross_attention_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])

        # 自注意力层（瓶颈token之间的交互）
        self.self_attention_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])

        # FFN层
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, d_model)
            )
            for _ in range(num_layers)
        ])

        # Layer Norm
        self.norm_layers = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(d_model),
                nn.LayerNorm(d_model),
                nn.LayerNorm(d_model)
            ])
            for _ in range(num_layers)
        ])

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

    def forward(
        self,
        video_features: Optional[torch.Tensor] = None,  # [B, T_v, D]
        sensor_features: Optional[torch.Tensor] = None,  # [B, T_s, D]
        env_features: Optional[torch.Tensor] = None      # [B, D]
    ) -> BaselineOutput:
        """
        Args:
            video_features: [B, T_v, D] 视频特征
            sensor_features: [B, T_s, D] 传感器特征
            env_features: [B, D] 环境特征
        """
        batch_size = (video_features.size(0) if video_features is not None
                     else sensor_features.size(0) if sensor_features is not None
                     else env_features.size(0))
        device = next(self.parameters()).device

        # 初始化瓶颈token
        bottleneck = self.bottleneck_tokens.expand(batch_size, -1, -1)  # [B, num_tokens, D]

        # 收集所有模态特征
        modality_features = []
        if video_features is not None:
            modality_features.append(video_features)
        if sensor_features is not None:
            modality_features.append(sensor_features)
        if env_features is not None:
            modality_features.append(env_features.unsqueeze(1))

        # 拼接所有模态: [B, T_total, D]
        if len(modality_features) == 0:
            raise ValueError("At least one modality must be provided")
        combined_features = torch.cat(modality_features, dim=1)

        # 多层瓶颈Transformer
        attention_maps = {}
        for i, (cross_attn, self_attn, ffn, norms) in enumerate(
            zip(self.cross_attention_layers, self.self_attention_layers,
                self.ffn_layers, self.norm_layers)
        ):
            # 1. 交叉注意力：瓶颈token从模态特征中提取信息
            cross_out, cross_attn_weights = cross_attn(
                bottleneck, combined_features, combined_features
            )
            bottleneck = norms[0](bottleneck + cross_out)
            attention_maps[f'cross_attn_layer{i}'] = cross_attn_weights

            # 2. 自注意力：瓶颈token之间交互
            self_out, self_attn_weights = self_attn(
                bottleneck, bottleneck, bottleneck
            )
            bottleneck = norms[1](bottleneck + self_out)
            attention_maps[f'self_attn_layer{i}'] = self_attn_weights

            # 3. FFN
            ffn_out = ffn(bottleneck)
            bottleneck = norms[2](bottleneck + ffn_out)

        # 池化瓶颈token
        fused_features = bottleneck.mean(dim=1)  # [B, D]

        # 预测
        collision_prob = self.collision_head(fused_features)
        risk_level = self.risk_head(fused_features)

        return BaselineOutput(
            collision_prob=collision_prob,
            risk_level=risk_level,
            fused_features=fused_features,
            attention_maps=attention_maps
        )


if __name__ == "__main__":
    # 测试代码
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 4
    temporal_len = 16
    d_model = 256

    # 模拟输入
    video_feat = torch.randn(batch_size, temporal_len, d_model).to(device)
    sensor_feat = torch.randn(batch_size, temporal_len, d_model).to(device)
    env_feat = torch.randn(batch_size, d_model).to(device)

    print("=" * 70)
    print("Testing Baseline Methods")
    print("=" * 70)

    # 测试SimpleFusion
    print("\n1. SimpleFusion")
    model1 = SimpleFusion(d_model, d_model, d_model).to(device)
    out1 = model1(video_feat, sensor_feat, env_feat)
    print(f"   Collision Prob: {out1.collision_prob.shape}")
    print(f"   Risk Level: {out1.risk_level.shape}")
    print(f"   Fused Features: {out1.fused_features.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model1.parameters()):,}")

    # 测试MMFormer
    print("\n2. MMFormer")
    model2 = MMFormer(d_model).to(device)
    out2 = model2(video_feat, sensor_feat, env_feat)
    print(f"   Collision Prob: {out2.collision_prob.shape}")
    print(f"   Risk Level: {out2.risk_level.shape}")
    print(f"   Fused Features: {out2.fused_features.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model2.parameters()):,}")

    # 测试MBT
    print("\n3. MBT (Multimodal Bottleneck Transformer)")
    model3 = MBT(d_model, num_bottleneck_tokens=4).to(device)
    out3 = model3(video_feat, sensor_feat, env_feat)
    print(f"   Collision Prob: {out3.collision_prob.shape}")
    print(f"   Risk Level: {out3.risk_level.shape}")
    print(f"   Fused Features: {out3.fused_features.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model3.parameters()):,}")
    print(f"   Attention Maps: {len(out3.attention_maps)} layers")

    print("\n" + "=" * 70)
    print("All baseline methods tested successfully!")
    print("=" * 70)
