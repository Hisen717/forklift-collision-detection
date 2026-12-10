"""
损失函数模块
包含Focal Loss、层次化损失、标签平滑等
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class FocalLoss(nn.Module):
    """
    Focal Loss用于处理类别不平衡
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: 预测logits [batch_size, num_classes]
            targets: 目标标签 [batch_size, num_classes] (multi-label) 或 [batch_size] (single-label)
        """
        # 计算BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        # 计算p_t
        probs = torch.sigmoid(inputs)
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # 计算focal weight
        focal_weight = (1 - p_t) ** self.gamma

        # 应用alpha权重
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_weight = alpha_t * focal_weight

        # 计算focal loss
        focal_loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class HierarchicalFocalLoss(nn.Module):
    """
    层次化Focal Loss
    联合优化主类别和子类别预测
    """

    def __init__(
        self,
        category_weight: float = 0.3,
        subcategory_weight: float = 0.7,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0
    ):
        super().__init__()
        self.category_weight = category_weight
        self.subcategory_weight = subcategory_weight

        # 主类别损失（交叉熵）
        self.category_loss_fn = nn.CrossEntropyLoss()

        # 子类别损失（Focal Loss）
        self.subcategory_loss_fn = FocalLoss(alpha=alpha, gamma=gamma)

    def forward(
        self,
        category_logits: torch.Tensor,
        category_targets: torch.Tensor,
        subcategory_logits: torch.Tensor,
        subcategory_targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            category_logits: 主类别预测 [batch_size, num_categories]
            category_targets: 主类别目标 [batch_size]
            subcategory_logits: 子类别预测 [batch_size, num_subcategories]
            subcategory_targets: 子类别目标 [batch_size, num_subcategories]

        Returns:
            包含各项损失的字典
        """
        # 主类别损失
        category_loss = self.category_loss_fn(category_logits, category_targets)

        # 子类别损失
        subcategory_loss = self.subcategory_loss_fn(subcategory_logits, subcategory_targets)

        # 总损失
        total_loss = (
            self.category_weight * category_loss +
            self.subcategory_weight * subcategory_loss
        )

        return {
            'total_loss': total_loss,
            'category_loss': category_loss,
            'subcategory_loss': subcategory_loss
        }


class LabelSmoothingLoss(nn.Module):
    """
    标签平滑损失
    防止模型过度自信
    """

    def __init__(self, num_classes: int, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: 预测logits [batch_size, num_classes]
            target: 目标标签 [batch_size] (类别索引)

        Returns:
            标签平滑损失
        """
        log_probs = F.log_softmax(pred, dim=-1)

        # 创建平滑标签
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)

        loss = torch.sum(-true_dist * log_probs, dim=-1)
        return loss.mean()


class WeightedBCELoss(nn.Module):
    """
    加权BCE损失
    根据类别重要性加权
    """

    def __init__(self, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.class_weights = class_weights

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: 预测logits [batch_size, num_classes]
            targets: 目标标签 [batch_size, num_classes]

        Returns:
            加权BCE损失
        """
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        if self.class_weights is not None:
            if self.class_weights.device != inputs.device:
                self.class_weights = self.class_weights.to(inputs.device)
            bce_loss = bce_loss * self.class_weights.unsqueeze(0)

        return bce_loss.mean()


class ConsistencyLoss(nn.Module):
    """
    一致性损失
    确保层次化预测和全局预测的一致性
    """

    def __init__(self, weight: float = 0.1):
        super().__init__()
        self.weight = weight

    def forward(
        self,
        hierarchical_probs: torch.Tensor,
        global_probs: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            hierarchical_probs: 层次化预测概率 [batch_size, num_classes]
            global_probs: 全局预测概率 [batch_size, num_classes]

        Returns:
            一致性损失
        """
        # KL散度
        kl_div = F.kl_div(
            torch.log(hierarchical_probs + 1e-8),
            global_probs,
            reduction='batchmean'
        )

        return self.weight * kl_div


class CombinedLoss(nn.Module):
    """
    组合损失函数
    结合多种损失
    """

    def __init__(
        self,
        use_focal: bool = True,
        use_hierarchical: bool = True,
        use_consistency: bool = True,
        focal_gamma: float = 2.0,
        focal_alpha: Optional[torch.Tensor] = None,
        category_weight: float = 0.3,
        subcategory_weight: float = 0.7,
        consistency_weight: float = 0.1
    ):
        super().__init__()

        self.use_focal = use_focal
        self.use_hierarchical = use_hierarchical
        self.use_consistency = use_consistency

        if use_focal:
            self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        if use_hierarchical:
            self.hierarchical_loss = HierarchicalFocalLoss(
                category_weight=category_weight,
                subcategory_weight=subcategory_weight,
                alpha=focal_alpha,
                gamma=focal_gamma
            )

        if use_consistency:
            self.consistency_loss = ConsistencyLoss(weight=consistency_weight)

    def forward(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: 模型输出字典
            targets: 目标标签字典

        Returns:
            损失字典
        """
        losses = {}
        total_loss = 0.0

        if self.use_hierarchical:
            hier_losses = self.hierarchical_loss(
                outputs['category_logits'],
                targets['category'],
                outputs['global_subcat_logits'],
                targets['subcategory']
            )
            losses.update(hier_losses)
            total_loss += hier_losses['total_loss']

        if self.use_consistency and 'hierarchical_subcat_probs' in outputs:
            consistency = self.consistency_loss(
                outputs['hierarchical_subcat_probs'],
                outputs['global_subcat_probs']
            )
            losses['consistency_loss'] = consistency
            total_loss += consistency

        losses['total_loss'] = total_loss
        return losses
