"""
时间对齐模块
Temporal Alignment Module for handling different sampling rates
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import numpy as np


class TemporalAligner(nn.Module):
    """
    时间对齐模块 - 处理不同采样率的多模态数据

    支持的对齐策略：
    1. Linear Interpolation - 线性插值
    2. Learnable Interpolation - 可学习插值
    3. Attention-based Alignment - 基于注意力的对齐
    """

    def __init__(
        self,
        d_model: int = 256,
        alignment_method: str = 'attention'  # 'linear', 'learnable', 'attention'
    ):
        super().__init__()
        self.d_model = d_model
        self.alignment_method = alignment_method

        if alignment_method == 'learnable':
            # 可学习的插值网络
            self.interpolation_net = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model)
            )
        elif alignment_method == 'attention':
            # 基于注意力的对齐
            self.query_proj = nn.Linear(d_model, d_model)
            self.key_proj = nn.Linear(d_model, d_model)
            self.value_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        source_features: torch.Tensor,
        target_length: int,
        source_timestamps: Optional[torch.Tensor] = None,
        target_timestamps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        对齐源特征到目标长度

        Args:
            source_features: [B, T_src, D] - 源特征序列
            target_length: int - 目标序列长度
            source_timestamps: [B, T_src] - 源时间戳（可选）
            target_timestamps: [B, T_tgt] - 目标时间戳（可选）

        Returns:
            aligned_features: [B, T_tgt, D] - 对齐后的特征
        """
        if self.alignment_method == 'linear':
            return self._linear_interpolation(source_features, target_length)
        elif self.alignment_method == 'learnable':
            return self._learnable_interpolation(source_features, target_length)
        elif self.alignment_method == 'attention':
            return self._attention_alignment(
                source_features, target_length,
                source_timestamps, target_timestamps
            )
        else:
            raise ValueError(f"Unknown alignment method: {self.alignment_method}")

    def _linear_interpolation(
        self,
        features: torch.Tensor,
        target_length: int
    ) -> torch.Tensor:
        """线性插值对齐"""
        # features: [B, T_src, D]
        batch_size, src_len, d_model = features.shape

        if src_len == target_length:
            return features

        # 转换为 [B, D, T_src] 用于插值
        features = features.transpose(1, 2)

        # 使用PyTorch的插值函数
        aligned = F.interpolate(
            features,
            size=target_length,
            mode='linear',
            align_corners=True
        )

        # 转回 [B, T_tgt, D]
        aligned = aligned.transpose(1, 2)

        return aligned

    def _learnable_interpolation(
        self,
        features: torch.Tensor,
        target_length: int
    ) -> torch.Tensor:
        """可学习插值对齐"""
        batch_size, src_len, d_model = features.shape

        if src_len == target_length:
            return features

        # 先用线性插值得到初始对齐
        aligned = self._linear_interpolation(features, target_length)

        # 使用可学习网络进行精细调整
        # 拼接原始插值结果和相邻帧信息
        aligned_shifted = torch.cat([
            aligned[:, 1:, :],
            aligned[:, -1:, :]
        ], dim=1)

        combined = torch.cat([aligned, aligned_shifted], dim=-1)
        refined = self.interpolation_net(combined)

        return refined

    def _attention_alignment(
        self,
        source_features: torch.Tensor,
        target_length: int,
        source_timestamps: Optional[torch.Tensor] = None,
        target_timestamps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """基于注意力的对齐"""
        batch_size, src_len, d_model = source_features.shape

        if src_len == target_length:
            return source_features

        # 生成目标查询位置
        if target_timestamps is None:
            # 均匀采样目标位置
            target_positions = torch.linspace(0, 1, target_length, device=source_features.device)
            target_positions = target_positions.unsqueeze(0).expand(batch_size, -1)
        else:
            target_positions = target_timestamps

        # 创建查询向量（基于位置编码）
        query = self._create_position_queries(target_positions, d_model)  # [B, T_tgt, D]

        # 计算注意力
        Q = self.query_proj(query)
        K = self.key_proj(source_features)
        V = self.value_proj(source_features)

        # 缩放点积注意力
        scale = d_model ** -0.5
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B, T_tgt, T_src]

        # 如果有时间戳信息，使用时间距离加权
        if source_timestamps is not None and target_timestamps is not None:
            time_weights = self._compute_temporal_weights(
                source_timestamps, target_timestamps
            )
            attn_scores = attn_scores + time_weights

        attn_weights = F.softmax(attn_scores, dim=-1)

        # 加权求和
        aligned = torch.matmul(attn_weights, V)  # [B, T_tgt, D]

        return aligned

    def _create_position_queries(
        self,
        positions: torch.Tensor,
        d_model: int
    ) -> torch.Tensor:
        """创建位置查询向量"""
        batch_size, seq_len = positions.shape

        # 使用正弦位置编码
        position_enc = torch.zeros(batch_size, seq_len, d_model, device=positions.device)

        div_term = torch.exp(torch.arange(0, d_model, 2, device=positions.device) *
                            (-np.log(10000.0) / d_model))

        position_enc[:, :, 0::2] = torch.sin(positions.unsqueeze(-1) * div_term)
        position_enc[:, :, 1::2] = torch.cos(positions.unsqueeze(-1) * div_term)

        return position_enc

    def _compute_temporal_weights(
        self,
        source_timestamps: torch.Tensor,
        target_timestamps: torch.Tensor
    ) -> torch.Tensor:
        """计算时间距离权重"""
        # source_timestamps: [B, T_src]
        # target_timestamps: [B, T_tgt]

        # 扩展维度用于广播
        src_time = source_timestamps.unsqueeze(1)  # [B, 1, T_src]
        tgt_time = target_timestamps.unsqueeze(2)  # [B, T_tgt, 1]

        # 计算时间距离
        time_diff = torch.abs(tgt_time - src_time)  # [B, T_tgt, T_src]

        # 转换为权重（距离越近权重越大）
        sigma = 0.1  # 时间窗口参数
        time_weights = -time_diff / sigma

        return time_weights


class MultiRateTemporalFusion(nn.Module):
    """
    多采样率时序融合模块
    处理视频（30fps）、传感器（100Hz）等不同采样率的数据
    """

    def __init__(
        self,
        d_model: int = 256,
        video_fps: int = 30,
        sensor_hz: int = 100,
        target_fps: int = 30,
        alignment_method: str = 'attention'
    ):
        super().__init__()

        self.d_model = d_model
        self.video_fps = video_fps
        self.sensor_hz = sensor_hz
        self.target_fps = target_fps

        # 为每个模态创建对齐器
        self.video_aligner = TemporalAligner(d_model, alignment_method)
        self.sensor_aligner = TemporalAligner(d_model, alignment_method)

        # 时序融合层
        self.temporal_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model)
        )

    def forward(
        self,
        video_features: torch.Tensor,
        sensor_features: torch.Tensor,
        video_timestamps: Optional[torch.Tensor] = None,
        sensor_timestamps: Optional[torch.Tensor] = None,
        target_length: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        融合不同采样率的时序数据

        Args:
            video_features: [B, T_v, D] - 视频特征
            sensor_features: [B, T_s, D] - 传感器特征
            video_timestamps: [B, T_v] - 视频时间戳
            sensor_timestamps: [B, T_s] - 传感器时间戳
            target_length: int - 目标序列长度

        Returns:
            fused_features: [B, T_tgt, D] - 融合后的特征
            aligned_video: [B, T_tgt, D] - 对齐后的视频特征
            aligned_sensor: [B, T_tgt, D] - 对齐后的传感器特征
        """
        if target_length is None:
            target_length = video_features.size(1)

        # 生成目标时间戳
        if video_timestamps is not None:
            target_timestamps = torch.linspace(
                video_timestamps[:, 0].min(),
                video_timestamps[:, -1].max(),
                target_length,
                device=video_features.device
            ).unsqueeze(0).expand(video_features.size(0), -1)
        else:
            target_timestamps = None

        # 对齐视频特征
        aligned_video = self.video_aligner(
            video_features,
            target_length,
            video_timestamps,
            target_timestamps
        )

        # 对齐传感器特征
        aligned_sensor = self.sensor_aligner(
            sensor_features,
            target_length,
            sensor_timestamps,
            target_timestamps
        )

        # 融合对齐后的特征
        concatenated = torch.cat([aligned_video, aligned_sensor], dim=-1)
        fused_features = self.temporal_fusion(concatenated)

        return fused_features, aligned_video, aligned_sensor


class AdaptiveSamplingModule(nn.Module):
    """
    自适应采样模块
    根据场景复杂度动态调整采样率
    """

    def __init__(
        self,
        d_model: int = 256,
        min_samples: int = 8,
        max_samples: int = 32
    ):
        super().__init__()

        self.d_model = d_model
        self.min_samples = min_samples
        self.max_samples = max_samples

        # 复杂度评估网络
        self.complexity_estimator = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        # 采样位置生成网络
        self.sampling_generator = nn.Sequential(
            nn.Linear(d_model + 1, 128),
            nn.ReLU(),
            nn.Linear(128, max_samples),
            nn.Sigmoid()
        )

    def forward(
        self,
        features: torch.Tensor,
        target_samples: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        自适应采样

        Args:
            features: [B, T, D] - 输入特征序列
            target_samples: int - 目标采样数（可选）

        Returns:
            sampled_features: [B, N, D] - 采样后的特征
            sampling_indices: [B, N] - 采样位置索引
        """
        batch_size, seq_len, d_model = features.shape

        # 评估序列复杂度
        avg_features = features.mean(dim=1)  # [B, D]
        complexity = self.complexity_estimator(avg_features)  # [B, 1]

        # 根据复杂度确定采样数
        if target_samples is None:
            num_samples = (self.min_samples +
                          (self.max_samples - self.min_samples) * complexity)
            num_samples = num_samples.squeeze(-1).round().long()  # [B]
        else:
            num_samples = torch.full((batch_size,), target_samples,
                                    dtype=torch.long, device=features.device)

        # 生成采样位置
        sampling_input = torch.cat([avg_features, complexity], dim=-1)
        sampling_probs = self.sampling_generator(sampling_input)  # [B, max_samples]

        # 选择top-k位置
        sampled_features_list = []
        sampling_indices_list = []

        for i in range(batch_size):
            k = num_samples[i].item()
            _, indices = torch.topk(sampling_probs[i], k)
            indices = indices.sort()[0]  # 保持时序顺序

            # 映射到实际序列位置
            actual_indices = (indices.float() / self.max_samples * seq_len).long()
            actual_indices = torch.clamp(actual_indices, 0, seq_len - 1)

            sampled_feat = features[i, actual_indices, :]
            sampled_features_list.append(sampled_feat)
            sampling_indices_list.append(actual_indices)

        # 填充到统一长度
        max_k = max(num_samples).item()
        sampled_features = torch.zeros(batch_size, max_k, d_model, device=features.device)
        sampling_indices = torch.zeros(batch_size, max_k, dtype=torch.long, device=features.device)

        for i in range(batch_size):
            k = num_samples[i].item()
            sampled_features[i, :k] = sampled_features_list[i]
            sampling_indices[i, :k] = sampling_indices_list[i]

        return sampled_features, sampling_indices


if __name__ == "__main__":
    # 测试时间对齐模块
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("="*60)
    print("Testing Temporal Alignment Module")
    print("="*60)

    # 测试1: 基本对齐
    aligner = TemporalAligner(d_model=256, alignment_method='attention').to(device)

    video_feat = torch.randn(4, 30, 256).to(device)  # 30fps
    sensor_feat = torch.randn(4, 100, 256).to(device)  # 100Hz

    aligned_sensor = aligner(sensor_feat, target_length=30)
    print(f"\n1. Basic Alignment:")
    print(f"   Video: {video_feat.shape}")
    print(f"   Sensor (original): {sensor_feat.shape}")
    print(f"   Sensor (aligned): {aligned_sensor.shape}")

    # 测试2: 多采样率融合
    fusion = MultiRateTemporalFusion(
        d_model=256,
        video_fps=30,
        sensor_hz=100,
        target_fps=30
    ).to(device)

    fused, aligned_v, aligned_s = fusion(video_feat, sensor_feat)
    print(f"\n2. Multi-Rate Fusion:")
    print(f"   Fused features: {fused.shape}")
    print(f"   Aligned video: {aligned_v.shape}")
    print(f"   Aligned sensor: {aligned_s.shape}")

    # 测试3: 自适应采样
    adaptive_sampler = AdaptiveSamplingModule(
        d_model=256,
        min_samples=8,
        max_samples=32
    ).to(device)

    long_sequence = torch.randn(4, 100, 256).to(device)
    sampled, indices = adaptive_sampler(long_sequence, target_samples=16)
    print(f"\n3. Adaptive Sampling:")
    print(f"   Original: {long_sequence.shape}")
    print(f"   Sampled: {sampled.shape}")
    print(f"   Indices: {indices.shape}")

    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)
