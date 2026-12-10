"""
单元测试
Unit Tests for Temporal Causal Reasoning Module
"""

import unittest
import torch
import numpy as np
from pathlib import Path

from .temporal_model import TemporalCausalModel, BiLSTMEncoder, TemporalAttention
from .causal_chain import CausalChainDetector, EventClassifier, CausalEvent
from .counterfactual import CounterfactualReasoning, InterventionEncoder
from .attention_viz import TemporalAttentionVisualizer


class TestTemporalModel(unittest.TestCase):
    """测试时序模型"""

    def setUp(self):
        self.batch_size = 4
        self.seq_len = 50
        self.input_dim = 128
        self.hidden_dim = 256

    def test_bilstm_encoder(self):
        """测试双向LSTM编码器"""
        encoder = BiLSTMEncoder(self.input_dim, self.hidden_dim, num_layers=2)
        x = torch.randn(self.batch_size, self.seq_len, self.input_dim)

        output, (h_n, c_n) = encoder(x)

        # 检查输出形状
        self.assertEqual(output.shape, (self.batch_size, self.seq_len, self.hidden_dim * 2))
        self.assertEqual(h_n.shape, (4, self.batch_size, self.hidden_dim))  # 2 layers * 2 directions

    def test_temporal_attention(self):
        """测试时序注意力"""
        attention = TemporalAttention(self.hidden_dim)
        lstm_output = torch.randn(self.batch_size, self.seq_len, self.hidden_dim * 2)

        context, attention_weights = attention(lstm_output)

        # 检查输出形状
        self.assertEqual(context.shape, (self.batch_size, self.hidden_dim * 2))
        self.assertEqual(attention_weights.shape, (self.batch_size, self.seq_len))

        # 检查注意力权重和为1
        self.assertTrue(torch.allclose(attention_weights.sum(dim=1), torch.ones(self.batch_size), atol=1e-5))

    def test_temporal_causal_model(self):
        """测试完整模型"""
        model = TemporalCausalModel(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=2,
            num_causal_factors=10
        )
        x = torch.randn(self.batch_size, self.seq_len, self.input_dim)

        outputs = model(x)

        # 检查所有输出
        self.assertIn('causal_factors', outputs)
        self.assertIn('risk_score', outputs)
        self.assertIn('attention_weights', outputs)
        self.assertIn('critical_moments', outputs)
        self.assertIn('temporal_features', outputs)

        # 检查形状
        self.assertEqual(outputs['causal_factors'].shape, (self.batch_size, 10))
        self.assertEqual(outputs['risk_score'].shape, (self.batch_size, 1))
        self.assertEqual(outputs['attention_weights'].shape, (self.batch_size, self.seq_len))
        self.assertEqual(outputs['critical_moments'].shape, (self.batch_size, self.seq_len))


class TestCausalChain(unittest.TestCase):
    """测试因果链检测"""

    def setUp(self):
        self.detector = CausalChainDetector(confidence_threshold=0.6)

    def test_event_detection(self):
        """测试事件检测"""
        seq_len = 50
        feature_dim = 512
        temporal_features = torch.randn(seq_len, feature_dim)
        event_classifier = EventClassifier(input_dim=feature_dim, num_events=8)

        events = self.detector.detect_events(temporal_features, event_classifier)

        # 检查事件列表
        self.assertIsInstance(events, list)
        for event in events:
            self.assertIsInstance(event, CausalEvent)
            self.assertGreaterEqual(event.confidence, 0.6)

    def test_causal_graph_building(self):
        """测试因果图构建"""
        events = [
            CausalEvent(timestamp=10, event_type='speeding', confidence=0.9, features=np.random.randn(128)),
            CausalEvent(timestamp=30, event_type='sharp_turn', confidence=0.85, features=np.random.randn(128)),
            CausalEvent(timestamp=45, event_type='collision', confidence=0.95, features=np.random.randn(128))
        ]
        temporal_features = np.random.randn(50, 128)

        causal_graph = self.detector.build_causal_graph(events, temporal_features)

        # 检查图结构
        self.assertEqual(len(causal_graph.nodes()), 3)
        self.assertGreaterEqual(len(causal_graph.edges()), 0)

    def test_pattern_matching(self):
        """测试模式匹配"""
        from causal_chain import CausalChain
        import networkx as nx

        events = [
            CausalEvent(timestamp=10, event_type='speeding', confidence=0.9, features=np.random.randn(128)),
            CausalEvent(timestamp=30, event_type='sharp_turn', confidence=0.85, features=np.random.randn(128)),
            CausalEvent(timestamp=40, event_type='loss_of_control', confidence=0.8, features=np.random.randn(128)),
            CausalEvent(timestamp=45, event_type='collision', confidence=0.95, features=np.random.randn(128))
        ]

        chain = CausalChain(
            events=events,
            causal_graph=nx.DiGraph(),
            chain_confidence=0.85
        )

        pattern = self.detector.match_pattern(chain)
        self.assertIsNotNone(pattern)
        self.assertEqual(pattern, ['speeding', 'sharp_turn', 'loss_of_control', 'collision'])


class TestCounterfactual(unittest.TestCase):
    """测试反事实推理"""

    def setUp(self):
        self.model = TemporalCausalModel(input_dim=128, hidden_dim=256)
        self.cf_reasoning = CounterfactualReasoning(self.model)

    def test_intervention_encoder(self):
        """测试干预编码器"""
        encoder = InterventionEncoder(feature_dim=128)
        intervention_vector = encoder.encode('decelerate')

        self.assertEqual(intervention_vector.shape, (128,))

    def test_counterfactual_generation(self):
        """测试反事实生成"""
        seq_len = 50
        feature_dim = 128
        original_sequence = torch.randn(seq_len, feature_dim)

        cf_sequence, scenario = self.cf_reasoning.generate_counterfactual(
            original_sequence,
            intervention='decelerate',
            intervention_time=25
        )

        # 检查输出
        self.assertEqual(cf_sequence.shape, original_sequence.shape)
        self.assertIsNotNone(scenario)
        self.assertEqual(scenario.intervention, 'decelerate')
        self.assertEqual(scenario.intervention_time, 25)

    def test_optimal_intervention_search(self):
        """测试最优干预搜索"""
        seq_len = 50
        feature_dim = 128
        original_sequence = torch.randn(seq_len, feature_dim)

        best_intervention, best_time, best_scenario = self.cf_reasoning.find_optimal_intervention(
            original_sequence,
            search_window=(10, 40)
        )

        # 检查结果
        self.assertIn(best_intervention, CounterfactualReasoning.INTERVENTIONS.keys())
        self.assertGreaterEqual(best_time, 10)
        self.assertLess(best_time, 40)
        self.assertIsNotNone(best_scenario)


class TestVisualization(unittest.TestCase):
    """测试可视化"""

    def setUp(self):
        self.visualizer = TemporalAttentionVisualizer()
        self.output_dir = Path('test_outputs')
        self.output_dir.mkdir(exist_ok=True)

    def tearDown(self):
        # 清理测试输出
        import shutil
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)

    def test_attention_visualization(self):
        """测试注意力可视化"""
        attention_weights = np.random.rand(50)
        attention_weights = attention_weights / attention_weights.sum()

        # 不应该抛出异常
        try:
            self.visualizer.visualize_attention_weights(
                attention_weights,
                save_path=str(self.output_dir / 'attention.png')
            )
        except Exception as e:
            self.fail(f"Visualization failed: {e}")

    def test_causal_graph_visualization(self):
        """测试因果图可视化"""
        import networkx as nx

        G = nx.DiGraph()
        G.add_edge(10, 30, weight=0.8)
        G.add_edge(30, 45, weight=0.9)

        event_types = {
            10: 'speeding',
            30: 'sharp_turn',
            45: 'collision'
        }

        try:
            self.visualizer.visualize_causal_graph(
                G,
                event_types,
                save_path=str(self.output_dir / 'causal_graph.png')
            )
        except Exception as e:
            self.fail(f"Visualization failed: {e}")


def run_tests():
    """运行所有测试"""
    unittest.main(argv=[''], verbosity=2, exit=False)


if __name__ == '__main__':
    run_tests()
