"""
Explainability API
Provides a unified interface for all explainability features
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
import logging

from .gradcam import GradCAMPlusPlus, MultiModalGradCAM, overlay_heatmap_on_image
from .shap_analyzer import SHAPAnalyzer, MultiModalSHAPAnalyzer, FeatureImportance
from .temporal_attention import TemporalAttentionVisualizer
from .decision_tracker import DecisionPathTracker, DecisionNode
from .nlg_explainer import NaturalLanguageExplainer, Explanation
from .visualizer import ExplainabilityVisualizer

logger = logging.getLogger(__name__)


class ExplainabilityAPI:
    """
    Unified API for all explainability features
    Provides easy-to-use interface for generating explanations
    """

    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str],
        target_layer: Optional[nn.Module] = None,
        attention_layer: Optional[nn.Module] = None,
        language: str = "zh"
    ):
        """
        Initialize explainability API

        Args:
            model: PyTorch model
            feature_names: List of feature names for SHAP
            target_layer: Target layer for Grad-CAM
            attention_layer: Attention layer for temporal visualization
            language: Language for explanations ("zh" or "en")
        """
        self.model = model
        self.feature_names = feature_names

        # Initialize components
        self.gradcam = GradCAMPlusPlus(model, target_layer)
        self.temporal_viz = TemporalAttentionVisualizer(model, attention_layer)
        self.decision_tracker = DecisionPathTracker(model)
        self.nlg_explainer = NaturalLanguageExplainer(language)
        self.visualizer = ExplainabilityVisualizer()

        # SHAP analyzer (initialized on demand)
        self.shap_analyzer = None

    def explain_single_prediction(
        self,
        video_input: torch.Tensor,
        sensor_input: Optional[torch.Tensor] = None,
        frame: Optional[np.ndarray] = None,
        sensor_values: Optional[Dict[str, Any]] = None,
        generate_visualization: bool = True
    ) -> Dict[str, Any]:
        """
        Generate comprehensive explanation for a single prediction

        Args:
            video_input: Video input tensor (B, C, T, H, W)
            sensor_input: Sensor input tensor (B, features)
            frame: Original video frame for visualization
            sensor_values: Dictionary of sensor values
            generate_visualization: Whether to generate visualization

        Returns:
            Dictionary with all explanation components
        """
        logger.info("Generating comprehensive explanation...")

        # Get model prediction
        with torch.no_grad():
            if sensor_input is not None:
                output = self.model(video_input, sensor_input)
            else:
                output = self.model(video_input)
            prediction = torch.sigmoid(output).cpu().numpy()[0, 0]

        # 1. Generate Grad-CAM heatmap
        logger.info("Generating attention heatmap...")
        heatmap = self.gradcam.generate_heatmap(video_input, normalize=True)

        # 2. Extract temporal attention
        logger.info("Extracting temporal attention...")
        temporal_attention = self.temporal_viz.extract_temporal_attention(video_input)
        key_frames = self.temporal_viz.get_key_frames(video_input, top_k=3)

        # 3. Analyze feature importance (if sensor data available)
        feature_importances = []
        if sensor_input is not None and self.shap_analyzer is not None:
            logger.info("Analyzing feature importance...")
            sensor_np = sensor_input.cpu().numpy()
            feature_importances = self.shap_analyzer.analyze_features(
                sensor_np, sensor_values
            )

        # 4. Track decision path
        logger.info("Tracking decision path...")
        self.decision_tracker.reset()
        _ = self.decision_tracker.track_inference(video_input)
        decision_summary = self.decision_tracker.summarize_path()

        # 5. Generate natural language explanation
        logger.info("Generating natural language explanation...")
        feature_imp_dicts = [
            {
                'name': f.feature_name,
                'importance': f.importance,
                'value': f.feature_value
            }
            for f in feature_importances
        ]

        attention_info = {
            'focus_region': 'center',  # Could be computed from heatmap
            'detected_objects': []
        }

        temporal_info = {
            'peak_time': key_frames[0] * 0.1 if key_frames else 0.0  # Assuming 10 FPS
        }

        explanation = self.nlg_explainer.explain_prediction(
            prediction,
            feature_imp_dicts,
            attention_info,
            sensor_values,
            temporal_info
        )

        # 6. Generate visualization
        visualization = None
        if generate_visualization and frame is not None:
            logger.info("Creating visualization...")
            # Convert heatmap to colored version
            heatmap_colored = cv2.applyColorMap(
                (heatmap * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

            visualization = self.visualizer.create_comprehensive_visualization(
                frame,
                heatmap_colored,
                prediction,
                feature_imp_dicts,
                temporal_attention,
                explanation.summary
            )

        # Compile results
        results = {
            'prediction': float(prediction),
            'heatmap': heatmap,
            'temporal_attention': temporal_attention,
            'key_frames': key_frames,
            'feature_importances': feature_importances,
            'decision_summary': decision_summary,
            'explanation': explanation,
            'visualization': visualization
        }

        logger.info("Explanation generation complete")
        return results

    def explain_video_sequence(
        self,
        video_path: str,
        output_path: str,
        sensor_data: Optional[List[Dict[str, Any]]] = None,
        fps: int = 30
    ):
        """
        Generate explanations for entire video sequence

        Args:
            video_path: Input video path
            output_path: Output video path with explanations
            sensor_data: List of sensor data per frame
            fps: Output video FPS
        """
        logger.info(f"Processing video: {video_path}")

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Total frames: {total_frames}")

        # Storage for results
        heatmaps = []
        predictions = []
        feature_importances_list = []
        explanations = []

        # Process frames
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Prepare input (simplified - would need proper preprocessing)
            # This is a placeholder - actual implementation would use proper video preprocessing
            frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).float() / 255.0

            # Get sensor data for this frame
            sensor_values = sensor_data[frame_idx] if sensor_data and frame_idx < len(sensor_data) else None

            # Generate explanation
            result = self.explain_single_prediction(
                frame_tensor,
                sensor_input=None,
                frame=frame_rgb,
                sensor_values=sensor_values,
                generate_visualization=False
            )

            heatmaps.append(result['heatmap'])
            predictions.append(result['prediction'])
            feature_importances_list.append([
                {
                    'name': f.feature_name,
                    'importance': f.importance
                }
                for f in result['feature_importances']
            ])
            explanations.append(result['explanation'].summary)

            frame_idx += 1

            if frame_idx % 30 == 0:
                logger.info(f"Processed {frame_idx}/{total_frames} frames")

        cap.release()

        # Create output video with explanations
        logger.info("Creating output video with explanations...")
        self.visualizer.create_video_with_explanations(
            video_path,
            output_path,
            heatmaps,
            predictions,
            feature_importances_list,
            explanations=explanations,
            fps=fps
        )

        logger.info(f"Saved explainability video to {output_path}")

    def compare_scenarios(
        self,
        scenarios: List[Dict[str, Any]],
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Compare multiple scenarios and explain differences

        Args:
            scenarios: List of scenario dictionaries with 'video_input', 'frame', 'label'
            output_path: Optional path to save comparison visualization

        Returns:
            Comparison results
        """
        logger.info(f"Comparing {len(scenarios)} scenarios...")

        results = []
        frames = []
        heatmaps = []
        predictions = []
        labels = []

        for idx, scenario in enumerate(scenarios):
            video_input = scenario['video_input']
            frame = scenario.get('frame')
            label = scenario.get('label', f'Scenario {idx+1}')

            # Generate explanation
            result = self.explain_single_prediction(
                video_input,
                frame=frame,
                generate_visualization=False
            )

            results.append(result)
            if frame is not None:
                frames.append(frame)
            heatmaps.append(result['heatmap'])
            predictions.append(result['prediction'])
            labels.append(label)

        # Generate comparison visualization
        comparison_viz = None
        if frames and output_path:
            comparison_viz = self.visualizer.create_comparison_visualization(
                frames, heatmaps, predictions, labels
            )
            cv2.imwrite(output_path, cv2.cvtColor(comparison_viz, cv2.COLOR_RGB2BGR))
            logger.info(f"Saved comparison to {output_path}")

        # Generate comparison explanation
        comparison_text = []
        for i in range(len(results) - 1):
            text = self.nlg_explainer.explain_comparison(
                results[i]['prediction'],
                results[i+1]['prediction'],
                labels[i],
                labels[i+1]
            )
            comparison_text.append(text)

        return {
            'individual_results': results,
            'comparison_visualization': comparison_viz,
            'comparison_explanations': comparison_text
        }

    def initialize_shap(
        self,
        background_data: Optional[np.ndarray] = None,
        num_background_samples: int = 100
    ):
        """
        Initialize SHAP analyzer with background data

        Args:
            background_data: Background dataset for SHAP
            num_background_samples: Number of background samples
        """
        logger.info("Initializing SHAP analyzer...")
        self.shap_analyzer = SHAPAnalyzer(
            self.model,
            self.feature_names,
            background_data,
            num_background_samples
        )
        logger.info("SHAP analyzer initialized")

    def export_decision_path(self, output_path: str):
        """Export decision path to JSON"""
        self.decision_tracker.export_to_json(output_path)
        logger.info(f"Exported decision path to {output_path}")

    def visualize_decision_path(self, output_path: str):
        """Visualize and save decision path"""
        fig = self.decision_tracker.visualize_path()
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved decision path visualization to {output_path}")


def create_explainability_api(
    model: nn.Module,
    feature_names: List[str],
    config: Optional[Dict[str, Any]] = None
) -> ExplainabilityAPI:
    """
    Factory function to create ExplainabilityAPI with configuration

    Args:
        model: PyTorch model
        feature_names: List of feature names
        config: Configuration dictionary

    Returns:
        Configured ExplainabilityAPI instance
    """
    config = config or {}

    api = ExplainabilityAPI(
        model=model,
        feature_names=feature_names,
        target_layer=config.get('target_layer'),
        attention_layer=config.get('attention_layer'),
        language=config.get('language', 'zh')
    )

    # Initialize SHAP if background data provided
    if 'background_data' in config:
        api.initialize_shap(
            background_data=config['background_data'],
            num_background_samples=config.get('num_background_samples', 100)
        )

    return api
