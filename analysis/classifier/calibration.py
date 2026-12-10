"""
置信度校准模块
使用Temperature Scaling校准模型输出概率
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import numpy as np


class TemperatureScaling(nn.Module):
    """
    Temperature Scaling用于校准模型置信度
    通过学习一个温度参数T来调整softmax输出
    """

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        应用温度缩放

        Args:
            logits: 模型输出logits [batch_size, num_classes]

        Returns:
            校准后的概率分布
        """
        return torch.softmax(logits / self.temperature, dim=-1)

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50
    ):
        """
        在验证集上学习最优温度参数

        Args:
            logits: 验证集logits [N, num_classes]
            labels: 验证集标签 [N]
            lr: 学习率
            max_iter: 最大迭代次数
        """
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_loss():
            optimizer.zero_grad()
            loss = nll_criterion(logits / self.temperature, labels)
            loss.backward()
            return loss

        optimizer.step(eval_loss)

        # 确保温度为正
        self.temperature.data = torch.clamp(self.temperature.data, min=0.01)

    def get_temperature(self) -> float:
        """获取当前温度值"""
        return self.temperature.item()


class MultiLabelTemperatureScaling(nn.Module):
    """
    多标签分类的温度缩放
    为每个类别学习独立的温度参数
    """

    def __init__(self, num_classes: int, temperature: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.temperature = nn.Parameter(torch.ones(num_classes) * temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        应用温度缩放

        Args:
            logits: 模型输出logits [batch_size, num_classes]

        Returns:
            校准后的概率
        """
        return torch.sigmoid(logits / self.temperature.unsqueeze(0))

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50
    ):
        """
        在验证集上学习最优温度参数

        Args:
            logits: 验证集logits [N, num_classes]
            labels: 验证集标签 [N, num_classes]
            lr: 学习率
            max_iter: 最大迭代次数
        """
        bce_criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_loss():
            optimizer.zero_grad()
            scaled_logits = logits / self.temperature.unsqueeze(0)
            loss = bce_criterion(scaled_logits, labels)
            loss.backward()
            return loss

        optimizer.step(eval_loss)

        # 确保温度为正
        self.temperature.data = torch.clamp(self.temperature.data, min=0.01)

    def get_temperatures(self) -> np.ndarray:
        """获取所有类别的温度值"""
        return self.temperature.detach().cpu().numpy()


class CalibrationMetrics:
    """
    校准度量指标
    """

    @staticmethod
    def expected_calibration_error(
        probs: torch.Tensor,
        labels: torch.Tensor,
        n_bins: int = 15
    ) -> float:
        """
        计算Expected Calibration Error (ECE)

        Args:
            probs: 预测概率 [N, num_classes]
            labels: 真实标签 [N]
            n_bins: 分箱数量

        Returns:
            ECE值
        """
        confidences, predictions = torch.max(probs, dim=1)
        accuracies = predictions.eq(labels)

        ece = 0.0
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)

        for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
            # 找到在当前bin中的样本
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
            prop_in_bin = in_bin.float().mean()

            if prop_in_bin.item() > 0:
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece.item()

    @staticmethod
    def maximum_calibration_error(
        probs: torch.Tensor,
        labels: torch.Tensor,
        n_bins: int = 15
    ) -> float:
        """
        计算Maximum Calibration Error (MCE)

        Args:
            probs: 预测概率 [N, num_classes]
            labels: 真实标签 [N]
            n_bins: 分箱数量

        Returns:
            MCE值
        """
        confidences, predictions = torch.max(probs, dim=1)
        accuracies = predictions.eq(labels)

        mce = 0.0
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)

        for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())

            if in_bin.any():
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                mce = max(mce, torch.abs(avg_confidence_in_bin - accuracy_in_bin).item())

        return mce

    @staticmethod
    def reliability_diagram_data(
        probs: torch.Tensor,
        labels: torch.Tensor,
        n_bins: int = 15
    ) -> tuple:
        """
        生成可靠性图数据

        Args:
            probs: 预测概率 [N, num_classes]
            labels: 真实标签 [N]
            n_bins: 分箱数量

        Returns:
            (bin_confidences, bin_accuracies, bin_counts)
        """
        confidences, predictions = torch.max(probs, dim=1)
        accuracies = predictions.eq(labels)

        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        bin_confidences = []
        bin_accuracies = []
        bin_counts = []

        for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())

            if in_bin.any():
                bin_confidences.append(confidences[in_bin].mean().item())
                bin_accuracies.append(accuracies[in_bin].float().mean().item())
                bin_counts.append(in_bin.sum().item())
            else:
                bin_confidences.append(0.0)
                bin_accuracies.append(0.0)
                bin_counts.append(0)

        return bin_confidences, bin_accuracies, bin_counts
