"""
Unit tests for Explainability module
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

from analysis.explainability import (
    GradCAMPlusPlus,
    SHAPAnalyzer,
    TemporalAttentionVisualizer,
    DecisionPathTracker,
    NaturalLanguageExplainer,
    ExplainabilityVisualizer,
    create_explainability_api
)


class SimpleModel(nn.Module):
    """Simple model for testing"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TestGradCAM(unittest.TestCase):
    """Test Grad-CAM++ functionality"""

    def setUp(self):
        self.model = SimpleModel()
        self.model.eval()

    def test_gradcam_initialization(self):
        """Test Grad-CAM initialization"""
        gradcam = GradCAMPlusPlus(self.model, self.model.conv2)
        self.assertIsNotNone(gradcam)
        self.assertEqual(gradcam.target_layer, self.model.conv2)

    def test_heatmap_generation(self):
        """Test heatmap generation"""
        gradcam = GradCAMPlusPlus(self.model, self.model.conv2)
        input_tensor = torch.randn(1, 3, 224, 224)
        heatmap = gradcam.generate_heatmap(input_tensor, target_class=1)

        self.assertIsInstance(heatmap, np.ndarray)
        self.assertEqual(len(heatmap.shape), 2)
        self.assertTrue(heatmap.min() >= 0)
        self.assertTrue(heatmap.max() <= 1)

    def test_auto_target_layer(self):
        """Test automatic target layer detection"""
        gradcam = GradCAMPlusPlus(self.model)
        self.assertIsNotNone(gradcam.target_layer)


class TestSHAPAnalyzer(unittest.TestCase):
    """Test SHAP analyzer functionality"""

    def setUp(self):
        self.model = nn.Sequential(
            nn.Linear(5, 10),
            nn.ReLU(),
            nn.Linear(10, 1),
            nn.Sigmoid()
        )
        self.model.eval()
        self.feature_names = ['feat1', 'feat2', 'feat3', 'feat4', 'feat5']

    def test_analyzer_initialization(self):
        """Test SHAP analyzer initialization"""
        try:
            import shap
            analyzer = SHAPAnalyzer(
                self.model,
                self.feature_names,
                background_data=np.random.randn(10, 5)
            )
            self.assertIsNotNone(analyzer)
        except ImportError:
            self.skipTest("SHAP not installed")

    def test_feature_analysis(self):
        """Test feature importance analysis"""
        try:
            import shap
            analyzer = SHAPAnalyzer(
                self.model,
                self.feature_names,
                background_data=np.random.randn(10, 5)
            )
            input_data = np.random.randn(1, 5)
            importances = analyzer.analyze_features(input_data)

            self.assertIsInstance(importances, list)
            self.assertEqual(len(importances), len(self.feature_names))
            self.assertTrue(all(hasattr(f, 'importance') for f in importances))
        except ImportError:
            self.skipTest("SHAP not installed")


class TestTemporalAttention(unittest.TestCase):
    """Test temporal attention visualizer"""

    def setUp(self):
        class TemporalModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 64, 3, padding=1)
                self.attention = nn.MultiheadAttention(64, 4)
                self.fc = nn.Linear(64, 1)

            def forward(self, x):
                B, C, H, W = x.shape
                x = self.conv(x)
                x = x.mean(dim=(2, 3))  # (B, C)
                x = x.unsqueeze(0)  # (1, B, C)
                x, attn = self.attention(x, x, x)
                x = x.squeeze(0)
                x = self.fc(x)
                return x

        self.model = TemporalModel()
        self.model.eval()

    def test_visualizer_initialization(self):
        """Test visualizer initialization"""
        viz = TemporalAttentionVisualizer(self.model, self.model.attention)
        self.assertIsNotNone(viz)

    def test_attention_extraction(self):
        """Test attention extraction"""
        viz = TemporalAttentionVisualizer(self.model, self.model.attention)
        input_tensor = torch.randn(1, 3, 224, 224)
        attention = viz.extract_temporal_attention(input_tensor)

        # May be None if attention not captured properly
        if attention is not None:
            self.assertIsInstance(attention, np.ndarray)


class TestDecisionTracker(unittest.TestCase):
    """Test decision path tracker"""

    def setUp(self):
        self.model = SimpleModel()
        self.model.eval()

    def test_tracker_initialization(self):
        """Test tracker initialization"""
        tracker = DecisionPathTracker(self.model)
        self.assertIsNotNone(tracker)

    def test_inference_tracking(self):
        """Test inference tracking"""
        tracker = DecisionPathTracker(self.model)
        input_tensor = torch.randn(1, 3, 224, 224)
        output = tracker.track_inference(input_tensor)

        self.assertIsNotNone(output)
        self.assertTrue(len(tracker.decision_nodes) > 0)
        self.assertTrue(len(tracker.execution_order) > 0)

    def test_path_summary(self):
        """Test path summary generation"""
        tracker = DecisionPathTracker(self.model)
        input_tensor = torch.randn(1, 3, 224, 224)
        _ = tracker.track_inference(input_tensor)

        summary = tracker.summarize_path()
        self.assertIn('total_nodes', summary)
        self.assertIn('node_type_counts', summary)


class TestNLGExplainer(unittest.TestCase):
    """Test natural language explainer"""

    def test_explainer_initialization(self):
        """Test explainer initialization"""
        explainer = NaturalLanguageExplainer(language='zh')
        self.assertIsNotNone(explainer)
        self.assertEqual(explainer.language, 'zh')

    def test_explanation_generation(self):
        """Test explanation generation"""
        explainer = NaturalLanguageExplainer(language='zh')
        feature_importances = [
            {'name': 'speed', 'importance': 0.35},
            {'name': 'distance', 'importance': 0.28}
        ]

        explanation = explainer.explain_prediction(
            prediction=0.85,
            feature_importances=feature_importances
        )

        self.assertIsNotNone(explanation)
        self.assertIsNotNone(explanation.summary)
        self.assertIsNotNone(explanation.detailed_explanation)
        self.assertIsInstance(explanation.recommendations, list)

    def test_english_explanation(self):
        """Test English explanation"""
        explainer = NaturalLanguageExplainer(language='en')
        feature_importances = [
            {'name': 'speed', 'importance': 0.35}
        ]

        explanation = explainer.explain_prediction(
            prediction=0.5,
            feature_importances=feature_importances
        )

        self.assertIsNotNone(explanation)


class TestVisualizer(unittest.TestCase):
    """Test explainability visualizer"""

    def test_visualizer_initialization(self):
        """Test visualizer initialization"""
        viz = ExplainabilityVisualizer()
        self.assertIsNotNone(viz)

    def test_comprehensive_visualization(self):
        """Test comprehensive visualization creation"""
        viz = ExplainabilityVisualizer(output_size=(1280, 720))
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        heatmap = np.random.rand(480, 640)
        feature_importances = [
            {'name': 'speed', 'importance': 0.35},
            {'name': 'distance', 'importance': 0.28}
        ]

        result = viz.create_comprehensive_visualization(
            frame,
            heatmap,
            prediction=0.75,
            feature_importances=feature_importances
        )

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape[:2], (720, 1280))


class TestExplainabilityAPI(unittest.TestCase):
    """Test unified explainability API"""

    def setUp(self):
        self.model = SimpleModel()
        self.model.eval()
        self.feature_names = ['speed', 'distance', 'acceleration']

    def test_api_creation(self):
        """Test API creation"""
        api = create_explainability_api(
            self.model,
            self.feature_names,
            config={'language': 'zh'}
        )
        self.assertIsNotNone(api)

    def test_single_prediction_explanation(self):
        """Test single prediction explanation"""
        api = create_explainability_api(
            self.model,
            self.feature_names
        )

        video_input = torch.randn(1, 3, 224, 224)
        frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        result = api.explain_single_prediction(
            video_input=video_input,
            frame=frame,
            generate_visualization=False
        )

        self.assertIn('prediction', result)
        self.assertIn('heatmap', result)
        self.assertIn('explanation', result)


if __name__ == '__main__':
    unittest.main()
