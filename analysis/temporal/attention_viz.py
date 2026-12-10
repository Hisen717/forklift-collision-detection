"""
时序注意力可视化模块
Temporal Attention Visualization

可视化时序注意力权重，识别关键时刻
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import networkx as nx
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches


class TemporalAttentionVisualizer:
    """时序注意力可视化器"""

    def __init__(self, figsize: Tuple[int, int] = (15, 8)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8-darkgrid')

    def visualize_attention_weights(
        self,
        attention_weights: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        critical_threshold: float = 0.1,
        save_path: Optional[str] = None
    ):
        """
        可视化时序注意力权重

        Args:
            attention_weights: (seq_len,) 注意力权重
            timestamps: 时间戳（秒）
            critical_threshold: 关键时刻阈值
            save_path: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figsize, height_ratios=[2, 1])

        seq_len = len(attention_weights)
        if timestamps is None:
            timestamps = np.arange(seq_len) * 0.1  # 假设0.1秒间隔

        # 绘制注意力权重曲线
        ax1.plot(timestamps, attention_weights, linewidth=2, color='#2E86AB', label='Attention Weight')
        ax1.fill_between(timestamps, attention_weights, alpha=0.3, color='#2E86AB')

        # 标记关键时刻
        critical_indices = np.where(attention_weights > critical_threshold)[0]
        if len(critical_indices) > 0:
            ax1.scatter(
                timestamps[critical_indices],
                attention_weights[critical_indices],
                color='red',
                s=100,
                zorder=5,
                label='Critical Moments'
            )

            # 标注最关键的3个时刻
            top_k = min(3, len(critical_indices))
            top_indices = critical_indices[np.argsort(attention_weights[critical_indices])[-top_k:]]
            for idx in top_indices:
                ax1.annotate(
                    f't={timestamps[idx]:.1f}s\n{attention_weights[idx]:.3f}',
                    xy=(timestamps[idx], attention_weights[idx]),
                    xytext=(10, 10),
                    textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
                )

        ax1.axhline(y=critical_threshold, color='red', linestyle='--', alpha=0.5, label='Critical Threshold')
        ax1.set_xlabel('Time (seconds)', fontsize=12)
        ax1.set_ylabel('Attention Weight', fontsize=12)
        ax1.set_title('Temporal Attention Weights - Critical Moment Detection', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

        # 绘制热力图
        attention_heatmap = attention_weights.reshape(1, -1)
        im = ax2.imshow(attention_heatmap, cmap='YlOrRd', aspect='auto', interpolation='nearest')
        ax2.set_xlabel('Time Steps', fontsize=12)
        ax2.set_ylabel('Attention', fontsize=12)
        ax2.set_yticks([])

        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax2, orientation='horizontal', pad=0.1)
        cbar.set_label('Attention Intensity', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_causal_graph(
        self,
        causal_graph: nx.DiGraph,
        event_types: Dict[int, str],
        save_path: Optional[str] = None
    ):
        """
        可视化因果图谱

        Args:
            causal_graph: 因果有向图
            event_types: 节点ID到事件类型的映射
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # 使用层次布局
        pos = nx.spring_layout(causal_graph, k=2, iterations=50)

        # 绘制节点
        node_colors = []
        for node in causal_graph.nodes():
            event_type = event_types.get(node, 'unknown')
            if event_type == 'collision':
                node_colors.append('#E63946')  # 红色
            elif event_type in ['speeding', 'sharp_turn', 'sudden_brake']:
                node_colors.append('#F77F00')  # 橙色
            else:
                node_colors.append('#06AED5')  # 蓝色

        nx.draw_networkx_nodes(
            causal_graph,
            pos,
            node_color=node_colors,
            node_size=1000,
            alpha=0.9,
            ax=ax
        )

        # 绘制边（因果关系）
        edges = causal_graph.edges()
        weights = [causal_graph[u][v]['weight'] for u, v in edges]

        nx.draw_networkx_edges(
            causal_graph,
            pos,
            width=[w * 3 for w in weights],
            alpha=0.6,
            edge_color=weights,
            edge_cmap=plt.cm.Blues,
            arrows=True,
            arrowsize=20,
            arrowstyle='->',
            connectionstyle='arc3,rad=0.1',
            ax=ax
        )

        # 绘制标签
        labels = {node: f"{event_types.get(node, 'unknown')}\nt={node}" for node in causal_graph.nodes()}
        nx.draw_networkx_labels(
            causal_graph,
            pos,
            labels,
            font_size=9,
            font_weight='bold',
            ax=ax
        )

        # 添加图例
        legend_elements = [
            mpatches.Patch(color='#E63946', label='Collision'),
            mpatches.Patch(color='#F77F00', label='High Risk Events'),
            mpatches.Patch(color='#06AED5', label='Normal Events')
        ]
        ax.legend(handles=legend_elements, loc='upper right')

        ax.set_title('Causal Graph - Event Chain Analysis', fontsize=14, fontweight='bold')
        ax.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_counterfactual_comparison(
        self,
        original_risk: np.ndarray,
        counterfactual_risk: np.ndarray,
        intervention_time: int,
        intervention_name: str,
        timestamps: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        可视化反事实对比

        Args:
            original_risk: 原始风险曲线
            counterfactual_risk: 反事实风险曲线
            intervention_time: 干预时间点
            intervention_name: 干预措施名称
            timestamps: 时间戳
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        seq_len = len(original_risk)
        if timestamps is None:
            timestamps = np.arange(seq_len) * 0.1

        # 绘制原始风险
        ax.plot(timestamps, original_risk, linewidth=2, color='#E63946', label='Original Risk', linestyle='-')
        ax.fill_between(timestamps, original_risk, alpha=0.2, color='#E63946')

        # 绘制反事实风险
        ax.plot(timestamps, counterfactual_risk, linewidth=2, color='#06AED5', label='Counterfactual Risk', linestyle='--')
        ax.fill_between(timestamps, counterfactual_risk, alpha=0.2, color='#06AED5')

        # 标记干预时间点
        ax.axvline(x=timestamps[intervention_time], color='green', linestyle=':', linewidth=2, label='Intervention Time')
        ax.annotate(
            f'Intervention: {intervention_name}\nat t={timestamps[intervention_time]:.1f}s',
            xy=(timestamps[intervention_time], max(original_risk)),
            xytext=(20, -20),
            textcoords='offset points',
            bbox=dict(boxstyle='round,pad=0.5', fc='lightgreen', alpha=0.8),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2', color='green')
        )

        # 计算风险降低区域
        risk_reduction = original_risk - counterfactual_risk
        ax.fill_between(
            timestamps[intervention_time:],
            original_risk[intervention_time:],
            counterfactual_risk[intervention_time:],
            where=(original_risk[intervention_time:] > counterfactual_risk[intervention_time:]),
            alpha=0.3,
            color='green',
            label='Risk Reduction'
        )

        # 添加统计信息
        avg_reduction = np.mean(risk_reduction[intervention_time:])
        max_reduction = np.max(risk_reduction[intervention_time:])
        textstr = f'Avg Risk Reduction: {avg_reduction:.3f}\nMax Risk Reduction: {max_reduction:.3f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)

        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Collision Risk', fontsize=12)
        ax.set_title('Counterfactual Analysis - What If Scenario', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_temporal_features(
        self,
        temporal_features: np.ndarray,
        attention_weights: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        可视化时序特征的演化

        Args:
            temporal_features: (seq_len, feature_dim) 时序特征
            attention_weights: (seq_len,) 注意力权重
            save_path: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figsize, height_ratios=[3, 1])

        # 绘制特征热力图
        im = ax1.imshow(temporal_features.T, cmap='viridis', aspect='auto', interpolation='nearest')
        ax1.set_xlabel('Time Steps', fontsize=12)
        ax1.set_ylabel('Feature Dimensions', fontsize=12)
        ax1.set_title('Temporal Feature Evolution', fontsize=14, fontweight='bold')

        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax1)
        cbar.set_label('Feature Value', fontsize=10)

        # 如果提供了注意力权重，叠加显示
        if attention_weights is not None:
            ax2.plot(attention_weights, linewidth=2, color='#E63946')
            ax2.fill_between(range(len(attention_weights)), attention_weights, alpha=0.3, color='#E63946')
            ax2.set_xlabel('Time Steps', fontsize=12)
            ax2.set_ylabel('Attention', fontsize=12)
            ax2.set_title('Attention Weights', fontsize=12)
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
