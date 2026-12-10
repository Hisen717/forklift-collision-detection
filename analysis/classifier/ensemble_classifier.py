"""
集成分类器
使用多个模型投票提高预测准确性
"""
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
import numpy as np
from .hierarchical_classifier import HierarchicalCollisionClassifier
from .multi_label_classifier import MultiLabelCollisionClassifier


class EnsembleCollisionClassifier(nn.Module):
    """
    集成分类器：结合多个模型的预测
    支持投票、平均、加权平均等策略
    """

    def __init__(
        self,
        models: List[nn.Module],
        weights: Optional[List[float]] = None,
        ensemble_method: str = 'weighted_average'
    ):
        """
        Args:
            models: 模型列表
            weights: 模型权重（用于加权平均）
            ensemble_method: 集成方法 ['voting', 'average', 'weighted_average', 'stacking']
        """
        super().__init__()

        self.models = nn.ModuleList(models)
        self.num_models = len(models)
        self.ensemble_method = ensemble_method

        if weights is None:
            self.weights = [1.0 / self.num_models] * self.num_models
        else:
            assert len(weights) == self.num_models
            # 归一化权重
            total = sum(weights)
            self.weights = [w / total for w in weights]

        # Stacking元学习器（可选）
        if ensemble_method == 'stacking':
            self.meta_learner = nn.Sequential(
                nn.Linear(self.num_models * 24, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 24)
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入特征 [batch_size, input_dim]

        Returns:
            集成预测结果
        """
        all_predictions = []

        # 收集所有模型的预测
        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model(x)
                # 提取概率预测
                if 'global_subcat_probs' in output:
                    probs = output['global_subcat_probs']
                elif 'probs' in output:
                    probs = output['probs']
                else:
                    raise ValueError("Model output must contain 'probs' or 'global_subcat_probs'")
                all_predictions.append(probs)

        # 集成预测
        if self.ensemble_method == 'voting':
            ensemble_probs = self._voting(all_predictions)
        elif self.ensemble_method == 'average':
            ensemble_probs = self._average(all_predictions)
        elif self.ensemble_method == 'weighted_average':
            ensemble_probs = self._weighted_average(all_predictions)
        elif self.ensemble_method == 'stacking':
            ensemble_probs = self._stacking(all_predictions, x)
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

        return {
            'probs': ensemble_probs,
            'individual_predictions': all_predictions
        }

    def _voting(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """
        投票法：每个模型投票给概率最高的类别
        """
        batch_size, num_classes = predictions[0].shape
        votes = torch.zeros(batch_size, num_classes, device=predictions[0].device)

        for pred in predictions:
            # 获取每个样本的最高概率类别
            top_classes = torch.argmax(pred, dim=-1)
            # 为该类别投票
            votes.scatter_add_(1, top_classes.unsqueeze(1), torch.ones_like(top_classes.unsqueeze(1).float()))

        # 归一化为概率
        return votes / self.num_models

    def _average(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """
        简单平均
        """
        return torch.stack(predictions).mean(dim=0)

    def _weighted_average(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """
        加权平均
        """
        weighted_sum = torch.zeros_like(predictions[0])
        for pred, weight in zip(predictions, self.weights):
            weighted_sum += pred * weight
        return weighted_sum

    def _stacking(self, predictions: List[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        """
        Stacking：使用元学习器组合预测
        """
        # 拼接所有模型的预测
        stacked = torch.cat(predictions, dim=-1)
        # 通过元学习器
        logits = self.meta_learner(stacked)
        return torch.sigmoid(logits)

    def predict_top_k(
        self,
        x: torch.Tensor,
        k: int = 3,
        return_uncertainty: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        预测Top-K碰撞原因

        Args:
            x: 输入特征
            k: 返回前k个原因
            return_uncertainty: 是否返回不确定性估计

        Returns:
            top_k_indices: Top-K子类别索引
            top_k_probs: Top-K概率
            uncertainty: 不确定性（可选）
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            ensemble_probs = output['probs']

            # 获取Top-K
            top_k_probs, top_k_indices = torch.topk(ensemble_probs, k, dim=-1)

            uncertainty = None
            if return_uncertainty:
                # 计算预测不确定性（模型间的方差）
                individual_preds = torch.stack(output['individual_predictions'])
                uncertainty = torch.var(individual_preds, dim=0)

        return top_k_indices, top_k_probs, uncertainty

    def get_model_agreement(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算模型间的一致性

        Args:
            x: 输入特征

        Returns:
            一致性分数 [batch_size]
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            individual_preds = torch.stack(output['individual_predictions'])

            # 获取每个模型的Top-1预测
            top_classes = torch.argmax(individual_preds, dim=-1)

            # 计算一致性（最常见预测的频率）
            agreement_scores = []
            for i in range(top_classes.size(1)):
                sample_preds = top_classes[:, i]
                # 计算众数的频率
                unique, counts = torch.unique(sample_preds, return_counts=True)
                max_count = counts.max().item()
                agreement = max_count / self.num_models
                agreement_scores.append(agreement)

        return torch.tensor(agreement_scores)

    def update_weights(self, val_accuracies: List[float]):
        """
        根据验证集准确率更新模型权重

        Args:
            val_accuracies: 每个模型在验证集上的准确率
        """
        assert len(val_accuracies) == self.num_models

        # 使用softmax归一化
        accuracies = torch.tensor(val_accuracies)
        weights = torch.softmax(accuracies * 10, dim=0)  # 温度=0.1
        self.weights = weights.tolist()

    def get_diversity_score(self, x: torch.Tensor) -> float:
        """
        计算模型集成的多样性分数

        Args:
            x: 输入特征

        Returns:
            多样性分数（越高越好）
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            individual_preds = torch.stack(output['individual_predictions'])

            # 计算模型间预测的平均余弦距离
            diversity = 0.0
            count = 0

            for i in range(self.num_models):
                for j in range(i + 1, self.num_models):
                    # 余弦相似度
                    cos_sim = torch.cosine_similarity(
                        individual_preds[i],
                        individual_preds[j],
                        dim=-1
                    ).mean()
                    diversity += (1 - cos_sim).item()
                    count += 1

            return diversity / count if count > 0 else 0.0
