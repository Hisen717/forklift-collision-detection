"""
因果链识别模块
识别碰撞事件的因果链：超速→急转弯→失控→碰撞
"""

import torch
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from statsmodels.tsa.stattools import grangercausalitytests


@dataclass
class CausalEvent:
    """因果事件"""
    timestamp: float
    event_type: str
    confidence: float
    features: np.ndarray


@dataclass
class CausalChain:
    """因果链"""
    events: List[CausalEvent]
    causal_graph: nx.DiGraph
    chain_confidence: float
    trigger_point: Optional[int] = None


class CausalChainDetector:
    """因果链检测器"""

    # 定义因果事件类型
    EVENT_TYPES = [
        'speeding',           # 超速
        'sharp_turn',         # 急转弯
        'sudden_brake',       # 急刹车
        'loss_of_control',    # 失控
        'obstacle_detected',  # 检测到障碍物
        'blind_spot',         # 盲区
        'distraction',        # 分心
        'collision'           # 碰撞
    ]

    # 定义常见因果模式
    CAUSAL_PATTERNS = [
        ['speeding', 'sharp_turn', 'loss_of_control', 'collision'],
        ['distraction', 'obstacle_detected', 'sudden_brake', 'collision'],
        ['blind_spot', 'sharp_turn', 'collision'],
        ['speeding', 'sudden_brake', 'loss_of_control', 'collision']
    ]

    def __init__(self, confidence_threshold: float = 0.6):
        self.confidence_threshold = confidence_threshold

    def detect_events(
        self,
        temporal_features: torch.Tensor,
        event_classifier: torch.nn.Module
    ) -> List[CausalEvent]:
        """
        从时序特征中检测因果事件

        Args:
            temporal_features: (seq_len, feature_dim)
            event_classifier: 事件分类器
        Returns:
            检测到的因果事件列表
        """
        with torch.no_grad():
            event_probs = event_classifier(temporal_features)
            event_probs = torch.softmax(event_probs, dim=-1)

        events = []
        for t, probs in enumerate(event_probs):
            for event_idx, prob in enumerate(probs):
                if prob > self.confidence_threshold:
                    event = CausalEvent(
                        timestamp=t,
                        event_type=self.EVENT_TYPES[event_idx],
                        confidence=prob.item(),
                        features=temporal_features[t].cpu().numpy()
                    )
                    events.append(event)

        return events

    def build_causal_graph(
        self,
        events: List[CausalEvent],
        temporal_features: np.ndarray,
        max_lag: int = 5
    ) -> nx.DiGraph:
        """
        构建因果图谱
        使用Granger因果检验识别因果关系

        Args:
            events: 检测到的事件列表
            temporal_features: (seq_len, feature_dim)
            max_lag: Granger检验的最大滞后
        Returns:
            因果有向图
        """
        G = nx.DiGraph()

        # 添加节点
        for event in events:
            G.add_node(
                event.timestamp,
                event_type=event.event_type,
                confidence=event.confidence
            )

        # 使用Granger因果检验添加边
        for i, event_i in enumerate(events):
            for j, event_j in enumerate(events):
                if i >= j:
                    continue

                # 提取两个事件之间的时序特征
                t_i = int(event_i.timestamp)
                t_j = int(event_j.timestamp)

                if t_j - t_i > max_lag:
                    continue

                # 简化的因果检验：基于时序相关性
                causal_strength = self._compute_causal_strength(
                    event_i.features,
                    event_j.features,
                    temporal_features[t_i:t_j+1]
                )

                if causal_strength > 0.5:
                    G.add_edge(
                        event_i.timestamp,
                        event_j.timestamp,
                        weight=causal_strength,
                        causal_type=f"{event_i.event_type}->{event_j.event_type}"
                    )

        return G

    def _compute_causal_strength(
        self,
        feature_i: np.ndarray,
        feature_j: np.ndarray,
        temporal_window: np.ndarray
    ) -> float:
        """计算因果强度（简化版本）"""
        # 使用特征相似度和时序平滑度作为因果强度的代理
        similarity = np.dot(feature_i, feature_j) / (
            np.linalg.norm(feature_i) * np.linalg.norm(feature_j) + 1e-8
        )

        # 时序平滑度：特征变化的连续性
        if len(temporal_window) > 1:
            smoothness = 1.0 - np.mean(np.abs(np.diff(temporal_window, axis=0)))
        else:
            smoothness = 0.5

        return float(0.7 * similarity + 0.3 * smoothness)

    def identify_causal_chain(
        self,
        events: List[CausalEvent],
        causal_graph: nx.DiGraph
    ) -> CausalChain:
        """
        识别最可能的因果链

        Args:
            events: 事件列表
            causal_graph: 因果图
        Returns:
            识别出的因果链
        """
        # 找到所有从起始事件到碰撞的路径
        collision_events = [e for e in events if e.event_type == 'collision']

        if not collision_events:
            # 没有碰撞事件，返回空链
            return CausalChain(
                events=[],
                causal_graph=causal_graph,
                chain_confidence=0.0
            )

        # 找到最后一个碰撞事件
        collision_event = max(collision_events, key=lambda e: e.timestamp)

        # 找到所有可能的因果路径
        all_paths = []
        for start_event in events:
            if start_event.timestamp >= collision_event.timestamp:
                continue

            try:
                paths = list(nx.all_simple_paths(
                    causal_graph,
                    start_event.timestamp,
                    collision_event.timestamp
                ))
                all_paths.extend(paths)
            except nx.NetworkXNoPath:
                continue

        if not all_paths:
            # 没有找到路径，创建简单的时序链
            sorted_events = sorted(events, key=lambda e: e.timestamp)
            return CausalChain(
                events=sorted_events,
                causal_graph=causal_graph,
                chain_confidence=0.3
            )

        # 选择最强的因果路径
        best_path = max(all_paths, key=lambda p: self._path_strength(p, causal_graph))

        # 构建因果链
        chain_events = [
            next(e for e in events if e.timestamp == t)
            for t in best_path
        ]

        chain_confidence = self._path_strength(best_path, causal_graph)

        # 识别触发点（因果链中最关键的转折点）
        trigger_point = self._identify_trigger_point(chain_events, causal_graph)

        return CausalChain(
            events=chain_events,
            causal_graph=causal_graph,
            chain_confidence=chain_confidence,
            trigger_point=trigger_point
        )

    def _path_strength(self, path: List[int], graph: nx.DiGraph) -> float:
        """计算路径强度"""
        if len(path) < 2:
            return 0.0

        total_weight = 0.0
        for i in range(len(path) - 1):
            if graph.has_edge(path[i], path[i+1]):
                total_weight += graph[path[i]][path[i+1]]['weight']

        return total_weight / (len(path) - 1)

    def _identify_trigger_point(
        self,
        chain_events: List[CausalEvent],
        causal_graph: nx.DiGraph
    ) -> Optional[int]:
        """识别触发点 - 因果链中最关键的转折点"""
        if len(chain_events) < 2:
            return None

        max_impact = 0.0
        trigger_idx = 0

        for i in range(len(chain_events) - 1):
            # 计算该事件的下游影响
            downstream_impact = 0.0
            for j in range(i + 1, len(chain_events)):
                if causal_graph.has_edge(
                    chain_events[i].timestamp,
                    chain_events[j].timestamp
                ):
                    downstream_impact += causal_graph[
                        chain_events[i].timestamp
                    ][chain_events[j].timestamp]['weight']

            if downstream_impact > max_impact:
                max_impact = downstream_impact
                trigger_idx = i

        return trigger_idx

    def match_pattern(self, chain: CausalChain) -> Optional[List[str]]:
        """匹配预定义的因果模式"""
        event_sequence = [e.event_type for e in chain.events]

        for pattern in self.CAUSAL_PATTERNS:
            if self._is_subsequence(pattern, event_sequence):
                return pattern

        return None

    def _is_subsequence(self, pattern: List[str], sequence: List[str]) -> bool:
        """检查pattern是否是sequence的子序列"""
        pattern_idx = 0
        for event in sequence:
            if pattern_idx < len(pattern) and event == pattern[pattern_idx]:
                pattern_idx += 1
        return pattern_idx == len(pattern)


class EventClassifier(torch.nn.Module):
    """事件分类器 - 将时序特征分类为不同的因果事件"""

    def __init__(self, input_dim: int, num_events: int = 8):
        super().__init__()
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, num_events)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (seq_len, input_dim) or (batch, seq_len, input_dim)
        Returns:
            (seq_len, num_events) or (batch, seq_len, num_events)
        """
        return self.classifier(x)
