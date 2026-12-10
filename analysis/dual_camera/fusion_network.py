"""
双摄像头融合网络主模型
整合双流3D CNN、时空对齐、跨视角注意力和视角加权
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional

from .dual_stream_network import (
    DualStream3DCNN,
    SpatioTemporalAlignment,
    CrossViewAttention,
    ViewImportanceWeighting
)


class DualCameraFusionNetwork(nn.Module):
    """完整的双摄像头融合网络"""

    def __init__(self, num_classes: int = 24, in_channels: int = 3,
                 feature_dim: int = 512, use_attention: bool = True,
                 use_weighting: bool = True):
        """
        初始化双摄像头融合网络

        Args:
            num_classes: 分类类别数（24类碰撞原因）
            in_channels: 输入通道数
            feature_dim: 特征维度
            use_attention: 是否使用跨视角注意力
            use_weighting: 是否使用视角重要性加权
        """
        super().__init__()

        self.use_attention = use_attention
        self.use_weighting = use_weighting

        # 双流3D CNN
        self.dual_stream = DualStream3DCNN(in_channels)

        # 时空对齐
        self.alignment = SpatioTemporalAlignment(feature_dim)

        # 跨视角注意力
        if use_attention:
            self.attention = CrossViewAttention(feature_dim)

        # 视角重要性加权
        if use_weighting:
            self.weighting = ViewImportanceWeighting(feature_dim)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, view1: torch.Tensor, view2: torch.Tensor,
                return_features: bool = False) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            view1: 视角1输入 (B, C, T, H, W)
            view2: 视角2输入 (B, C, T, H, W)
            return_features: 是否返回中间特征

        Returns:
            包含logits和可选特征的字典
        """
        # 双流特征提取
        feat1, feat2 = self.dual_stream(view1, view2)

        # 时空对齐
        aligned_feat1, aligned_feat2 = self.alignment(feat1, feat2)

        # 特征融合
        if self.use_attention:
            fused_feat = self.attention(aligned_feat1, aligned_feat2)
            weights = None
        elif self.use_weighting:
            fused_feat, weights = self.weighting(aligned_feat1, aligned_feat2)
        else:
            # 简单平均融合
            fused_feat = (aligned_feat1 + aligned_feat2) / 2
            weights = None

        # 分类
        logits = self.classifier(fused_feat)

        output = {'logits': logits}

        if return_features:
            output.update({
                'view1_features': feat1,
                'view2_features': feat2,
                'aligned_feat1': aligned_feat1,
                'aligned_feat2': aligned_feat2,
                'fused_features': fused_feat,
                'view_weights': weights
            })

        return output

    def extract_features(self, view1: torch.Tensor, view2: torch.Tensor) -> torch.Tensor:
        """
        提取融合特征（用于下游任务）

        Args:
            view1: 视角1输入
            view2: 视角2输入

        Returns:
            融合特征向量
        """
        with torch.no_grad():
            output = self.forward(view1, view2, return_features=True)
            return output['fused_features']


class ViewConsistencyLoss(nn.Module):
    """视角一致性损失"""

    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """
        计算两个视角特征的一致性损失

        Args:
            feat1: 视角1特征 (B, D)
            feat2: 视角2特征 (B, D)

        Returns:
            一致性损失标量
        """
        # L2归一化
        feat1_norm = F.normalize(feat1, p=2, dim=1)
        feat2_norm = F.normalize(feat2, p=2, dim=1)

        # 计算余弦相似度
        similarity = torch.sum(feat1_norm * feat2_norm, dim=1)

        # 一致性损失（最大化相似度）
        loss = -torch.mean(similarity / self.temperature)

        return loss


class DualCameraLoss(nn.Module):
    """双摄像头网络的组合损失"""

    def __init__(self, num_classes: int = 24, consistency_weight: float = 0.1):
        super().__init__()

        self.num_classes = num_classes
        self.consistency_weight = consistency_weight

        # 分类损失
        self.ce_loss = nn.CrossEntropyLoss()

        # 一致性损失
        self.consistency_loss = ViewConsistencyLoss()

    def forward(self, outputs: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        计算总损失

        Args:
            outputs: 模型输出字典
            targets: 目标标签 (B,)

        Returns:
            损失字典
        """
        # 分类损失
        ce_loss = self.ce_loss(outputs['logits'], targets)

        # 一致性损失
        if 'aligned_feat1' in outputs and 'aligned_feat2' in outputs:
            cons_loss = self.consistency_loss(
                outputs['aligned_feat1'],
                outputs['aligned_feat2']
            )
        else:
            cons_loss = torch.tensor(0.0, device=ce_loss.device)

        # 总损失
        total_loss = ce_loss + self.consistency_weight * cons_loss

        return {
            'total_loss': total_loss,
            'ce_loss': ce_loss,
            'consistency_loss': cons_loss
        }
