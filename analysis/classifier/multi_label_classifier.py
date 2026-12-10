"""
多标签碰撞原因分类器
一次碰撞可能有多个原因
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import sys
sys.path.append('..')
from ..taxonomy.collision_taxonomy import CollisionTaxonomy


class MultiLabelCollisionClassifier(nn.Module):
    """
    多标签分类器：支持一次碰撞预测多个原因
    使用BCE Loss和类别加权
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: List[int] = [512, 256, 128],
        num_classes: int = 24,
        dropout: float = 0.3,
        use_attention: bool = True
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.use_attention = use_attention

        # 构建多层感知机
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)

        # 注意力机制（可选）
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(prev_dim, prev_dim // 2),
                nn.Tanh(),
                nn.Linear(prev_dim // 2, 1),
                nn.Softmax(dim=1)
            )

        # 分类头
        self.classifier = nn.Linear(prev_dim, num_classes)

        # 类别权重（根据严重程度）
        self.register_buffer('class_weights', self._compute_class_weights())

    def _compute_class_weights(self) -> torch.Tensor:
        """根据严重程度计算类别权重"""
        weights = []
        for code in CollisionTaxonomy.SUBCATEGORIES.keys():
            subcat = CollisionTaxonomy.get_subcategory(code)
            weights.append(subcat.severity_weight)
        return torch.tensor(weights, dtype=torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入特征 [batch_size, input_dim]
            return_features: 是否返回中间特征

        Returns:
            包含预测结果的字典
        """
        # 特征提取
        features = self.feature_extractor(x)

        # 注意力加权（可选）
        if self.use_attention:
            attention_weights = self.attention(features)
            features = features * attention_weights

        # 分类
        logits = self.classifier(features)
        probs = torch.sigmoid(logits)

        output = {
            'logits': logits,
            'probs': probs,
        }

        if return_features:
            output['features'] = features
            if self.use_attention:
                output['attention_weights'] = attention_weights

        return output

    def predict_multi_label(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
        top_k: int = 3
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        多标签预测

        Args:
            x: 输入特征
            threshold: 概率阈值
            top_k: 最多返回前k个原因

        Returns:
            predicted_labels: 预测的标签索引
            predicted_probs: 对应的概率
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            probs = output['probs']

            # 方法1：基于阈值
            mask = probs >= threshold

            # 方法2：Top-K
            top_k_probs, top_k_indices = torch.topk(probs, min(top_k, self.num_classes), dim=-1)

            # 结合两种方法
            predicted_labels = []
            predicted_probs = []

            for i in range(probs.size(0)):
                # 获取超过阈值的标签
                threshold_labels = torch.where(mask[i])[0]
                threshold_probs = probs[i, threshold_labels]

                # 如果没有超过阈值的，使用Top-K
                if len(threshold_labels) == 0:
                    labels = top_k_indices[i]
                    probs_i = top_k_probs[i]
                else:
                    # 合并并去重
                    all_labels = torch.cat([threshold_labels, top_k_indices[i]])
                    all_labels = torch.unique(all_labels)
                    probs_i = probs[i, all_labels]

                    # 按概率排序
                    sorted_indices = torch.argsort(probs_i, descending=True)
                    labels = all_labels[sorted_indices][:top_k]
                    probs_i = probs_i[sorted_indices][:top_k]

                predicted_labels.append(labels)
                predicted_probs.append(probs_i)

        return predicted_labels, predicted_probs

    def get_weighted_predictions(
        self,
        x: torch.Tensor,
        top_k: int = 3
    ) -> Tuple[List[str], List[float]]:
        """
        获取加权预测结果（考虑严重程度）

        Args:
            x: 输入特征
            top_k: 返回前k个原因

        Returns:
            原因名称列表和加权概率列表
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            probs = output['probs']

            # 应用严重程度权重
            weighted_probs = probs * self.class_weights.unsqueeze(0)

            # 获取Top-K
            top_k_probs, top_k_indices = torch.topk(
                weighted_probs, min(top_k, self.num_classes), dim=-1
            )

            # 转换为名称
            all_subcats = list(CollisionTaxonomy.SUBCATEGORIES.keys())
            results = []

            for i in range(top_k_indices.size(0)):
                names = []
                probs_list = []
                for j in range(top_k):
                    idx = top_k_indices[i, j].item()
                    code = all_subcats[idx]
                    subcat = CollisionTaxonomy.get_subcategory(code)
                    names.append(f"{code}: {subcat.name}")
                    probs_list.append(top_k_probs[i, j].item())
                results.append((names, probs_list))

        return results
