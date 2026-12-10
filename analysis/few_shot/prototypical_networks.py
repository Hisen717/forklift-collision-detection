"""
Prototypical Networks for Few-Shot Classification
基于原型网络的少样本分类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import numpy as np


class PrototypicalNetwork(nn.Module):
    """
    原型网络用于少样本分类
    支持1-shot到5-shot的快速适应
    """

    def __init__(
        self,
        encoder: nn.Module,
        distance_metric: str = 'euclidean',
        temperature: float = 1.0
    ):
        """
        Args:
            encoder: 特征编码器
            distance_metric: 距离度量 ('euclidean', 'cosine', 'learned')
            temperature: 温度参数用于softmax
        """
        super().__init__()
        self.encoder = encoder
        self.distance_metric = distance_metric
        self.temperature = temperature

        # 可学习的距离度量
        if distance_metric == 'learned':
            encoder_dim = self._get_encoder_dim()
            self.distance_transform = nn.Sequential(
                nn.Linear(encoder_dim, encoder_dim),
                nn.ReLU(),
                nn.Linear(encoder_dim, encoder_dim)
            )

    def _get_encoder_dim(self) -> int:
        """获取编码器输出维度"""
        if hasattr(self.encoder, 'output_dim'):
            return self.encoder.output_dim
        return 512

    def compute_prototypes(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算每个类别的原型（类中心）

        Args:
            support_features: (N_support, D) 支持集特征
            support_labels: (N_support,) 支持集标签

        Returns:
            prototypes: (N_classes, D) 每个类别的原型
        """
        unique_labels = torch.unique(support_labels)
        n_classes = len(unique_labels)
        feature_dim = support_features.size(1)

        prototypes = torch.zeros(
            n_classes,
            feature_dim,
            device=support_features.device
        )

        for idx, label in enumerate(unique_labels):
            mask = support_labels == label
            class_features = support_features[mask]
            # 原型 = 类内样本的均值
            prototypes[idx] = class_features.mean(dim=0)

        return prototypes

    def compute_distances(
        self,
        query_features: torch.Tensor,
        prototypes: torch.Tensor
    ) -> torch.Tensor:
        """
        计算查询样本到原型的距离

        Args:
            query_features: (N_query, D)
            prototypes: (N_classes, D)

        Returns:
            distances: (N_query, N_classes)
        """
        if self.distance_metric == 'euclidean':
            # 欧氏距离
            distances = torch.cdist(query_features, prototypes, p=2)

        elif self.distance_metric == 'cosine':
            # 余弦距离
            query_norm = F.normalize(query_features, dim=1)
            proto_norm = F.normalize(prototypes, dim=1)
            similarities = torch.mm(query_norm, proto_norm.t())
            distances = 1 - similarities

        elif self.distance_metric == 'learned':
            # 可学习的距离度量
            query_transformed = self.distance_transform(query_features)
            proto_transformed = self.distance_transform(prototypes)
            distances = torch.cdist(query_transformed, proto_transformed, p=2)

        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")

        return distances

    def forward(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor,
        query_data: Dict[str, torch.Tensor],
        query_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            support_data: 支持集数据
            support_labels: (N_support,) 支持集标签
            query_data: 查询集数据
            query_labels: (N_query,) 查询集标签（可选，用于计算损失）

        Returns:
            输出字典包含logits, predictions, loss等
        """
        # 编码支持集和查询集
        support_features = self.encoder(**support_data)
        query_features = self.encoder(**query_data)

        # 计算原型
        prototypes = self.compute_prototypes(support_features, support_labels)

        # 计算距离
        distances = self.compute_distances(query_features, prototypes)

        # 转换为logits（距离越小，logit越大）
        logits = -distances / self.temperature

        # 预测
        predictions = torch.argmax(logits, dim=1)

        outputs = {
            'logits': logits,
            'predictions': predictions,
            'prototypes': prototypes,
            'support_features': support_features,
            'query_features': query_features,
            'distances': distances
        }

        # 计算损失
        if query_labels is not None:
            loss = F.cross_entropy(logits, query_labels)
            outputs['loss'] = loss

            # 计算准确率
            accuracy = (predictions == query_labels).float().mean()
            outputs['accuracy'] = accuracy

        return outputs

    def predict(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor,
        query_data: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        预测查询样本的类别

        Returns:
            predictions: (N_query,) 预测标签
        """
        with torch.no_grad():
            outputs = self.forward(support_data, support_labels, query_data)
            return outputs['predictions']


class TransductivePrototypicalNetwork(PrototypicalNetwork):
    """
    转导式原型网络
    利用查询集样本来优化原型
    """

    def __init__(
        self,
        encoder: nn.Module,
        distance_metric: str = 'euclidean',
        temperature: float = 1.0,
        n_iterations: int = 3,
        alpha: float = 0.5
    ):
        super().__init__(encoder, distance_metric, temperature)
        self.n_iterations = n_iterations
        self.alpha = alpha  # 查询集样本的权重

    def refine_prototypes(
        self,
        prototypes: torch.Tensor,
        query_features: torch.Tensor,
        query_soft_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        使用查询集样本优化原型

        Args:
            prototypes: (N_classes, D) 初始原型
            query_features: (N_query, D) 查询集特征
            query_soft_labels: (N_query, N_classes) 软标签

        Returns:
            refined_prototypes: (N_classes, D) 优化后的原型
        """
        n_classes = prototypes.size(0)
        feature_dim = prototypes.size(1)

        refined_prototypes = prototypes.clone()

        for c in range(n_classes):
            # 查询样本对该类的贡献
            weights = query_soft_labels[:, c].unsqueeze(1)  # (N_query, 1)
            weighted_features = query_features * weights  # (N_query, D)

            # 加权平均
            query_contribution = weighted_features.sum(dim=0) / (weights.sum() + 1e-8)

            # 混合原始原型和查询集贡献
            refined_prototypes[c] = (
                (1 - self.alpha) * prototypes[c] +
                self.alpha * query_contribution
            )

        return refined_prototypes

    def forward(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor,
        query_data: Dict[str, torch.Tensor],
        query_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """转导式前向传播，迭代优化原型"""
        # 编码
        support_features = self.encoder(**support_data)
        query_features = self.encoder(**query_data)

        # 初始原型
        prototypes = self.compute_prototypes(support_features, support_labels)

        # 迭代优化
        for _ in range(self.n_iterations):
            # 计算距离和logits
            distances = self.compute_distances(query_features, prototypes)
            logits = -distances / self.temperature

            # 软标签
            soft_labels = F.softmax(logits, dim=1)

            # 优化原型
            prototypes = self.refine_prototypes(
                prototypes,
                query_features,
                soft_labels
            )

        # 最终预测
        distances = self.compute_distances(query_features, prototypes)
        logits = -distances / self.temperature
        predictions = torch.argmax(logits, dim=1)

        outputs = {
            'logits': logits,
            'predictions': predictions,
            'prototypes': prototypes,
            'support_features': support_features,
            'query_features': query_features,
            'distances': distances
        }

        if query_labels is not None:
            loss = F.cross_entropy(logits, query_labels)
            outputs['loss'] = loss
            accuracy = (predictions == query_labels).float().mean()
            outputs['accuracy'] = accuracy

        return outputs


class HierarchicalPrototypicalNetwork(PrototypicalNetwork):
    """
    层次化原型网络
    支持细粒度和粗粒度的分类
    """

    def __init__(
        self,
        encoder: nn.Module,
        coarse_classes: Dict[int, List[int]],  # 粗类到细类的映射
        distance_metric: str = 'euclidean',
        temperature: float = 1.0
    ):
        """
        Args:
            coarse_classes: {粗类id: [细类id列表]}
                例如: {0: [0, 1, 2], 1: [3, 4, 5]}
        """
        super().__init__(encoder, distance_metric, temperature)
        self.coarse_classes = coarse_classes
        self.n_coarse_classes = len(coarse_classes)

    def compute_hierarchical_prototypes(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算细粒度和粗粒度原型

        Returns:
            fine_prototypes: 细粒度原型
            coarse_prototypes: 粗粒度原型
        """
        # 细粒度原型
        fine_prototypes = self.compute_prototypes(support_features, support_labels)

        # 粗粒度原型
        feature_dim = support_features.size(1)
        coarse_prototypes = torch.zeros(
            self.n_coarse_classes,
            feature_dim,
            device=support_features.device
        )

        for coarse_id, fine_ids in self.coarse_classes.items():
            # 粗类原型 = 所属细类原型的均值
            fine_ids_tensor = torch.tensor(fine_ids, device=support_features.device)
            coarse_prototypes[coarse_id] = fine_prototypes[fine_ids_tensor].mean(dim=0)

        return fine_prototypes, coarse_prototypes

    def forward(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor,
        query_data: Dict[str, torch.Tensor],
        query_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """层次化分类"""
        # 编码
        support_features = self.encoder(**support_data)
        query_features = self.encoder(**query_data)

        # 计算层次化原型
        fine_prototypes, coarse_prototypes = self.compute_hierarchical_prototypes(
            support_features, support_labels
        )

        # 粗粒度分类
        coarse_distances = self.compute_distances(query_features, coarse_prototypes)
        coarse_logits = -coarse_distances / self.temperature
        coarse_predictions = torch.argmax(coarse_logits, dim=1)

        # 细粒度分类
        fine_distances = self.compute_distances(query_features, fine_prototypes)
        fine_logits = -fine_distances / self.temperature
        fine_predictions = torch.argmax(fine_logits, dim=1)

        outputs = {
            'fine_logits': fine_logits,
            'fine_predictions': fine_predictions,
            'coarse_logits': coarse_logits,
            'coarse_predictions': coarse_predictions,
            'fine_prototypes': fine_prototypes,
            'coarse_prototypes': coarse_prototypes
        }

        if query_labels is not None:
            # 细粒度损失
            fine_loss = F.cross_entropy(fine_logits, query_labels)

            # 粗粒度标签
            coarse_labels = torch.zeros_like(query_labels)
            for coarse_id, fine_ids in self.coarse_classes.items():
                for fine_id in fine_ids:
                    coarse_labels[query_labels == fine_id] = coarse_id

            # 粗粒度损失
            coarse_loss = F.cross_entropy(coarse_logits, coarse_labels)

            # 总损失
            outputs['loss'] = fine_loss + 0.3 * coarse_loss
            outputs['fine_loss'] = fine_loss
            outputs['coarse_loss'] = coarse_loss

            # 准确率
            fine_accuracy = (fine_predictions == query_labels).float().mean()
            coarse_accuracy = (coarse_predictions == coarse_labels).float().mean()
            outputs['fine_accuracy'] = fine_accuracy
            outputs['coarse_accuracy'] = coarse_accuracy

        return outputs


if __name__ == "__main__":
    print("Testing Prototypical Networks...")

    # 创建简单编码器
    class SimpleEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.output_dim = 128
            self.net = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 128)
            )

        def forward(self, x):
            return self.net(x)

    encoder = SimpleEncoder()

    # 测试基础原型网络
    proto_net = PrototypicalNetwork(encoder, distance_metric='euclidean')

    # 模拟5-way 5-shot任务
    n_classes = 5
    n_support = 5
    n_query = 15

    support_data = {'x': torch.randn(n_classes * n_support, 512)}
    support_labels = torch.arange(n_classes).repeat_interleave(n_support)
    query_data = {'x': torch.randn(n_query, 512)}
    query_labels = torch.randint(0, n_classes, (n_query,))

    outputs = proto_net(support_data, support_labels, query_data, query_labels)
    print(f"Loss: {outputs['loss'].item():.4f}")
    print(f"Accuracy: {outputs['accuracy'].item():.4f}")

    # 测试转导式原型网络
    trans_proto_net = TransductivePrototypicalNetwork(encoder, n_iterations=3)
    outputs = trans_proto_net(support_data, support_labels, query_data, query_labels)
    print(f"Transductive Accuracy: {outputs['accuracy'].item():.4f}")

    # 测试层次化原型网络
    coarse_classes = {0: [0, 1], 1: [2, 3], 2: [4]}
    hier_proto_net = HierarchicalPrototypicalNetwork(encoder, coarse_classes)
    outputs = hier_proto_net(support_data, support_labels, query_data, query_labels)
    print(f"Fine Accuracy: {outputs['fine_accuracy'].item():.4f}")
    print(f"Coarse Accuracy: {outputs['coarse_accuracy'].item():.4f}")

    print("All tests passed!")
