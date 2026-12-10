"""
时序因果推理核心模型
基于双向LSTM/GRU提取时序特征
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional


class BiLSTMEncoder(nn.Module):
    """双向LSTM编码器"""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            output: (batch, seq_len, hidden_dim*2)
            (h_n, c_n): hidden states
        """
        output, (h_n, c_n) = self.lstm(x)
        return output, (h_n, c_n)


class TemporalAttention(nn.Module):
    """时序注意力机制 - 识别关键时刻"""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_output: (batch, seq_len, hidden_dim*2)
        Returns:
            context: (batch, hidden_dim*2) - 加权上下文向量
            attention_weights: (batch, seq_len) - 注意力权重
        """
        attention_scores = self.attention(lstm_output).squeeze(-1)
        attention_weights = torch.softmax(attention_scores, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_output).squeeze(1)
        return context, attention_weights


class TemporalCausalModel(nn.Module):
    """时序因果推理主模型"""

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_causal_factors: int = 10,
        dropout: float = 0.3
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 双向LSTM编码器
        self.encoder = BiLSTMEncoder(input_dim, hidden_dim, num_layers, dropout)

        # 时序注意力
        self.attention = TemporalAttention(hidden_dim)

        # 因果因子预测头
        self.causal_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_causal_factors),
            nn.Sigmoid()
        )

        # 碰撞风险预测头
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        # 关键时刻检测头
        self.critical_moment_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim) - 时序特征序列
        Returns:
            dict with keys:
                - causal_factors: (batch, num_causal_factors) - 因果因子
                - risk_score: (batch, 1) - 碰撞风险分数
                - attention_weights: (batch, seq_len) - 时序注意力权重
                - critical_moments: (batch, seq_len) - 关键时刻分数
                - temporal_features: (batch, seq_len, hidden_dim*2) - 时序特征
        """
        # LSTM编码
        lstm_output, _ = self.encoder(x)

        # 时序注意力
        context, attention_weights = self.attention(lstm_output)

        # 因果因子预测
        causal_factors = self.causal_head(context)

        # 风险预测
        risk_score = self.risk_head(context)

        # 关键时刻检测（对每个时间步）
        critical_moments = self.critical_moment_head(lstm_output).squeeze(-1)

        return {
            'causal_factors': causal_factors,
            'risk_score': risk_score,
            'attention_weights': attention_weights,
            'critical_moments': critical_moments,
            'temporal_features': lstm_output,
            'context': context
        }

    def extract_temporal_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取时序特征用于下游任务"""
        lstm_output, _ = self.encoder(x)
        return lstm_output
