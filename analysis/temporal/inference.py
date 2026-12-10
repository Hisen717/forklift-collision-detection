"""
推理脚本
Inference Script for Temporal Causal Reasoning
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json

from .temporal_model import TemporalCausalModel
from .causal_chain import CausalChainDetector, EventClassifier
from .counterfactual import CounterfactualReasoning
from .attention_viz import TemporalAttentionVisualizer


class TemporalCausalInference:
    """时序因果推理推理器"""

    def __init__(
        self,
        model_path: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device

        # 加载模型
        self.model = self._load_model(model_path)
        self.model.eval()

        # 初始化组件
        self.causal_detector = CausalChainDetector()
        self.event_classifier = EventClassifier(input_dim=512, num_events=8).to(device)
        self.counterfactual = CounterfactualReasoning(self.model)
        self.visualizer = TemporalAttentionVisualizer()

    def _load_model(self, model_path: str) -> TemporalCausalModel:
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)

        model = TemporalCausalModel(
            input_dim=128,
            hidden_dim=256,
            num_layers=2,
            num_causal_factors=10
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)

        return model

    def analyze_sequence(
        self,
        sequence: np.ndarray,
        visualize: bool = True,
        save_dir: Optional[str] = None
    ) -> Dict:
        """
        分析时序序列

        Args:
            sequence: (seq_len, feature_dim) 时序特征
            visualize: 是否可视化
            save_dir: 保存目录
        Returns:
            分析结果字典
        """
        # 转换为tensor
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # 模型推理
            outputs = self.model(sequence_tensor)

            # 提取结果
            risk_score = outputs['risk_score'].cpu().numpy()[0, 0]
            attention_weights = outputs['attention_weights'].cpu().numpy()[0]
            critical_moments = outputs['critical_moments'].cpu().numpy()[0]
            temporal_features = outputs['temporal_features'].cpu().numpy()[0]
            causal_factors = outputs['causal_factors'].cpu().numpy()[0]

        # 检测因果事件
        events = self.causal_detector.detect_events(
            torch.FloatTensor(temporal_features).to(self.device),
            self.event_classifier
        )

        # 构建因果图
        causal_graph = self.causal_detector.build_causal_graph(
            events,
            temporal_features
        )

        # 识别因果链
        causal_chain = self.causal_detector.identify_causal_chain(events, causal_graph)

        # 匹配因果模式
        matched_pattern = self.causal_detector.match_pattern(causal_chain)

        # 寻找最优干预
        best_intervention, best_time, best_scenario = self.counterfactual.find_optimal_intervention(
            torch.FloatTensor(sequence).to(self.device)
        )

        # 生成反事实序列
        counterfactual_seq, _ = self.counterfactual.generate_counterfactual(
            torch.FloatTensor(sequence).to(self.device),
            best_intervention,
            best_time
        )

        # 计算反事实风险
        with torch.no_grad():
            cf_outputs = self.model(counterfactual_seq.unsqueeze(0))
            cf_risk_scores = cf_outputs['risk_score'].cpu().numpy()[0]

        # 可视化
        if visualize and save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

            # 可视化注意力权重
            self.visualizer.visualize_attention_weights(
                attention_weights,
                save_path=str(save_dir / 'attention_weights.png')
            )

            # 可视化因果图
            if len(causal_graph.nodes()) > 0:
                event_types = {e.timestamp: e.event_type for e in events}
                self.visualizer.visualize_causal_graph(
                    causal_graph,
                    event_types,
                    save_path=str(save_dir / 'causal_graph.png')
                )

            # 可视化反事实对比
            original_risks = np.full(len(sequence), risk_score)
            self.visualizer.visualize_counterfactual_comparison(
                original_risks,
                cf_risk_scores,
                best_time,
                CounterfactualReasoning.INTERVENTIONS[best_intervention],
                save_path=str(save_dir / 'counterfactual_comparison.png')
            )

            # 可视化时序特征
            self.visualizer.visualize_temporal_features(
                temporal_features,
                attention_weights,
                save_path=str(save_dir / 'temporal_features.png')
            )

        # 构建结果
        result = {
            'risk_score': float(risk_score),
            'causal_factors': causal_factors.tolist(),
            'attention_weights': attention_weights.tolist(),
            'critical_moments': critical_moments.tolist(),
            'events': [
                {
                    'timestamp': e.timestamp,
                    'type': e.event_type,
                    'confidence': e.confidence
                }
                for e in events
            ],
            'causal_chain': {
                'events': [
                    {
                        'timestamp': e.timestamp,
                        'type': e.event_type,
                        'confidence': e.confidence
                    }
                    for e in causal_chain.events
                ],
                'confidence': causal_chain.chain_confidence,
                'trigger_point': causal_chain.trigger_point,
                'matched_pattern': matched_pattern
            },
            'counterfactual': {
                'best_intervention': best_intervention,
                'intervention_name': CounterfactualReasoning.INTERVENTIONS[best_intervention],
                'intervention_time': best_time,
                'original_risk': best_scenario.original_risk,
                'counterfactual_risk': best_scenario.counterfactual_risk,
                'risk_reduction': best_scenario.risk_reduction,
                'success_probability': best_scenario.success_probability
            }
        }

        return result

    def batch_analyze(
        self,
        sequences: List[np.ndarray],
        output_dir: str
    ) -> List[Dict]:
        """批量分析"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for i, sequence in enumerate(sequences):
            print(f'Analyzing sequence {i+1}/{len(sequences)}...')

            save_dir = output_dir / f'sequence_{i}'
            result = self.analyze_sequence(
                sequence,
                visualize=True,
                save_dir=str(save_dir)
            )
            results.append(result)

            # 保存结果
            with open(save_dir / 'analysis_result.json', 'w') as f:
                json.dump(result, f, indent=2)

        return results


def main():
    """主推理函数"""
    # 加载推理器
    inferencer = TemporalCausalInference(
        model_path='checkpoints/temporal_causal/best_model.pth'
    )

    # 示例：分析单个序列
    # 假设从视频中提取的时序特征
    sequence = np.random.randn(100, 128)  # (seq_len, feature_dim)

    result = inferencer.analyze_sequence(
        sequence,
        visualize=True,
        save_dir='outputs/analysis'
    )

    print('\n=== Analysis Result ===')
    print(f'Risk Score: {result["risk_score"]:.4f}')
    print(f'Number of Events: {len(result["events"])}')
    print(f'Causal Chain Confidence: {result["causal_chain"]["confidence"]:.4f}')
    print(f'Best Intervention: {result["counterfactual"]["intervention_name"]} at t={result["counterfactual"]["intervention_time"]}')
    print(f'Risk Reduction: {result["counterfactual"]["risk_reduction"]:.4f}')
    print(f'Success Probability: {result["counterfactual"]["success_probability"]:.4f}')


if __name__ == '__main__':
    main()
