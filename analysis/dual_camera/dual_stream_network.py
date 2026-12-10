"""
双流3D CNN网络
用于处理双摄像头视频数据
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class SharedBottomLayers(nn.Module):
    """共享底层特征提取器"""

    def __init__(self, in_channels: int = 3):
        super().__init__()

        # 3D卷积层用于时空特征提取
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=(3, 7, 7),
                               stride=(1, 2, 2), padding=(1, 3, 3))
        self.bn1 = nn.BatchNorm3d(64)

        self.conv2 = nn.Conv3d(64, 128, kernel_size=(3, 5, 5),
                               stride=(1, 2, 2), padding=(1, 2, 2))
        self.bn2 = nn.BatchNorm3d(128)

        self.conv3 = nn.Conv3d(128, 256, kernel_size=(3, 3, 3),
                               stride=(2, 2, 2), padding=(1, 1, 1))
        self.bn3 = nn.BatchNorm3d(256)

        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, H, W)

        Returns:
            共享特征 (B, 256, T', H', W')
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = F.relu(self.bn3(self.conv3(x)))

        return x


class IndependentHighLayers(nn.Module):
    """独立高层特征提取器"""

    def __init__(self):
        super().__init__()

        self.conv4 = nn.Conv3d(256, 512, kernel_size=(3, 3, 3),
                               stride=(2, 2, 2), padding=(1, 1, 1))
        self.bn4 = nn.BatchNorm3d(512)

        self.conv5 = nn.Conv3d(512, 512, kernel_size=(3, 3, 3),
                               stride=(1, 1, 1), padding=(1, 1, 1))
        self.bn5 = nn.BatchNorm3d(512)

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 256, T, H, W)

        Returns:
            视角特征 (B, 512)
        """
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        return x


class DualStream3DCNN(nn.Module):
    """双流3D CNN网络"""

    def __init__(self, in_channels: int = 3):
        super().__init__()

        # 共享底层
        self.shared_bottom = SharedBottomLayers(in_channels)

        # 独立高层（两个视角）
        self.view1_high = IndependentHighLayers()
        self.view2_high = IndependentHighLayers()

    def forward(self, view1: torch.Tensor, view2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            view1: 视角1输入 (B, C, T, H, W)
            view2: 视角2输入 (B, C, T, H, W)

        Returns:
            (view1_features, view2_features) 每个为 (B, 512)
        """
        # 共享底层特征提取
        shared_feat1 = self.shared_bottom(view1)
        shared_feat2 = self.shared_bottom(view2)

        # 独立高层特征提取
        feat1 = self.view1_high(shared_feat1)
        feat2 = self.view2_high(shared_feat2)

        return feat1, feat2


class SpatioTemporalAlignment(nn.Module):
    """时空对齐模块，处理视角差异"""

    def __init__(self, feature_dim: int = 512):
        super().__init__()

        # 可学习的对齐变换
        self.align_transform = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )

        # 时间对齐
        self.temporal_align = nn.LSTM(feature_dim, feature_dim // 2,
                                      num_layers=2, batch_first=True,
                                      bidirectional=True)

    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feat1: 视角1特征 (B, D)
            feat2: 视角2特征 (B, D)

        Returns:
            对齐后的特征对
        """
        # 空间对齐
        aligned_feat1 = self.align_transform(feat1)
        aligned_feat2 = self.align_transform(feat2)

        # 时间对齐（假设特征包含时序信息）
        # 这里简化处理，实际应用中可能需要更复杂的时序建模
        feat1_expanded = aligned_feat1.unsqueeze(1)  # (B, 1, D)
        feat2_expanded = aligned_feat2.unsqueeze(1)

        feat1_temporal, _ = self.temporal_align(feat1_expanded)
        feat2_temporal, _ = self.temporal_align(feat2_expanded)

        feat1_aligned = feat1_temporal.squeeze(1)
        feat2_aligned = feat2_temporal.squeeze(1)

        return feat1_aligned, feat2_aligned


class CrossViewAttention(nn.Module):
    """跨视角注意力融合模块"""

    def __init__(self, feature_dim: int = 512, num_heads: int = 8):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads

        # 多头注意力
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)

        self.out_proj = nn.Linear(feature_dim, feature_dim)

        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 4, feature_dim)
        )

    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat1: 视角1特征 (B, D)
            feat2: 视角2特征 (B, D)

        Returns:
            融合特征 (B, D)
        """
        B = feat1.size(0)

        # 堆叠两个视角
        feats = torch.stack([feat1, feat2], dim=1)  # (B, 2, D)

        # 多头注意力
        Q = self.query(feats).view(B, 2, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(feats).view(B, 2, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(feats).view(B, 2, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)

        # 应用注意力
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, 2, -1)

        # 输出投影
        attn_output = self.out_proj(attn_output)

        # 残差连接和层归一化
        feats = self.norm1(feats + attn_output)

        # 前馈网络
        ffn_output = self.ffn(feats)
        feats = self.norm2(feats + ffn_output)

        # 融合两个视角（平均池化）
        fused = feats.mean(dim=1)

        return fused


class ViewImportanceWeighting(nn.Module):
    """视角重要性动态加权模块"""

    def __init__(self, feature_dim: int = 512):
        super().__init__()

        self.weight_net = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat1: 视角1特征 (B, D)
            feat2: 视角2特征 (B, D)

        Returns:
            加权融合特征 (B, D)
        """
        # 拼接特征
        concat_feat = torch.cat([feat1, feat2], dim=1)

        # 计算权重
        weights = self.weight_net(concat_feat)  # (B, 2)

        # 加权融合
        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]

        fused = w1 * feat1 + w2 * feat2

        return fused, weights
