"""
反事实推理模块
Counterfactual Reasoning Module

实现"如果...会怎样"的推理，例如：如果减速会怎样？
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CounterfactualScenario:
    """反事实场景"""
    intervention: str  # 干预措施
    intervention_time: int  # 干预时间点
    original_risk: float  # 原始风险
    counterfactual_risk: float  # 反事实风险
    risk_reduction: float  # 风险降低
    success_probability: float  # 成功避免碰撞的概率


class CounterfactualReasoning:
    """反事实推理器"""

    # 定义可能的干预措施
    INTERVENTIONS = {
        'decelerate': '减速',
        'stop': '停车',
        'turn_left': '左转',
        'turn_right': '右转',
        'reverse': '倒车',
        'honk': '鸣笛警告'
    }

    def __init__(self, temporal_model: nn.Module):
        self.temporal_model = temporal_model
        self.intervention_encoder = InterventionEncoder()

    def generate_counterfactual(
        self,
        original_sequence: torch.Tensor,
        intervention: str,
        intervention_time: int
    ) -> Tuple[torch.Tensor, CounterfactualScenario]:
        """
        生成反事实序列

        Args:
            original_sequence: (seq_len, feature_dim) 原始时序序列
            intervention: 干预措施类型
            intervention_time: 干预时间点
        Returns:
            counterfactual_sequence: 反事实序列
            scenario: 反事实场景分析
        """
        # 编码干预措施
        intervention_vector = self.intervention_encoder.encode(intervention)

        # 创建反事实序列
        counterfactual_sequence = original_sequence.clone()

        # 在干预时间点之后应用干预效果
        for t in range(intervention_time, len(original_sequence)):
            # 计算干预的衰减效果
            decay = self._compute_intervention_decay(t - intervention_time)
            counterfactual_sequence[t] = self._apply_intervention(
                counterfactual_sequence[t],
                intervention_vector,
                decay
            )

        # 评估原始和反事实场景的风险
        with torch.no_grad():
            original_output = self.temporal_model(original_sequence.unsqueeze(0))
            counterfactual_output = self.temporal_model(counterfactual_sequence.unsqueeze(0))

            original_risk = original_output['risk_score'].item()
            counterfactual_risk = counterfactual_output['risk_score'].item()

        risk_reduction = original_risk - counterfactual_risk
        success_probability = self._compute_success_probability(
            risk_reduction,
            intervention_time,
            len(original_sequence)
        )

        scenario = CounterfactualScenario(
            intervention=intervention,
            intervention_time=intervention_time,
            original_risk=original_risk,
            counterfactual_risk=counterfactual_risk,
            risk_reduction=risk_reduction,
            success_probability=success_probability
        )

        return counterfactual_sequence, scenario

    def find_optimal_intervention(
        self,
        original_sequence: torch.Tensor,
        search_window: Tuple[int, int] = None
    ) -> Tuple[str, int, CounterfactualScenario]:
        """
        寻找最优干预措施和时机

        Args:
            original_sequence: 原始序列
            search_window: 搜索时间窗口 (start, end)
        Returns:
            best_intervention: 最优干预措施
            best_time: 最优干预时间
            best_scenario: 最优场景
        """
        if search_window is None:
            search_window = (0, len(original_sequence) - 1)

        best_scenario = None
        best_intervention = None
        best_time = None
        max_risk_reduction = -float('inf')

        # 遍历所有干预措施和时间点
        for intervention in self.INTERVENTIONS.keys():
            for t in range(search_window[0], search_window[1]):
                _, scenario = self.generate_counterfactual(
                    original_sequence,
                    intervention,
                    t
                )

                # 综合考虑风险降低和成功概率
                effectiveness = scenario.risk_reduction * scenario.success_probability

                if effectiveness > max_risk_reduction:
                    max_risk_reduction = effectiveness
                    best_scenario = scenario
                    best_intervention = intervention
                    best_time = t

        return best_intervention, best_time, best_scenario

    def _apply_intervention(
        self,
        feature: torch.Tensor,
        intervention_vector: torch.Tensor,
        decay: float
    ) -> torch.Tensor:
        """应用干预效果到特征向量"""
        # 简化模型：线性混合原始特征和干预向量
        alpha = 0.3 * decay  # 干预强度
        return (1 - alpha) * feature + alpha * intervention_vector

    def _compute_intervention_decay(self, time_since_intervention: int) -> float:
        """计算干预效果的时间衰减"""
        # 指数衰减
        decay_rate = 0.1
        return np.exp(-decay_rate * time_since_intervention)

    def _compute_success_probability(
        self,
        risk_reduction: float,
        intervention_time: int,
        sequence_length: int
    ) -> float:
        """计算成功避免碰撞的概率"""
        # 考虑风险降低程度和干预时机
        time_factor = (sequence_length - intervention_time) / sequence_length
        risk_factor = max(0, min(1, risk_reduction))

        # 越早干预，成功概率越高
        return risk_factor * (0.5 + 0.5 * time_factor)

    def analyze_multiple_scenarios(
        self,
        original_sequence: torch.Tensor,
        interventions: List[Tuple[str, int]]
    ) -> List[CounterfactualScenario]:
        """分析多个反事实场景"""
        scenarios = []
        for intervention, time in interventions:
            _, scenario = self.generate_counterfactual(
                original_sequence,
                intervention,
                time
            )
            scenarios.append(scenario)
        return scenarios


class InterventionEncoder(nn.Module):
    """干预措施编码器"""

    def __init__(self, feature_dim: int = 128):
        super().__init__()
        self.feature_dim = feature_dim

        # 为每种干预措施学习一个嵌入向量
        num_interventions = len(CounterfactualReasoning.INTERVENTIONS)
        self.embeddings = nn.Embedding(num_interventions, feature_dim)

        # 干预类型到索引的映射
        self.intervention_to_idx = {
            intervention: idx
            for idx, intervention in enumerate(CounterfactualReasoning.INTERVENTIONS.keys())
        }

    def encode(self, intervention: str) -> torch.Tensor:
        """编码干预措施"""
        idx = self.intervention_to_idx[intervention]
        return self.embeddings(torch.tensor(idx))

    def forward(self, intervention_indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            intervention_indices: (batch,) 干预措施索引
        Returns:
            (batch, feature_dim) 干预嵌入
        """
        return self.embeddings(intervention_indices)
