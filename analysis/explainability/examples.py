"""
Example usage of the Explainability module
Demonstrates how to use XAI features for collision detection
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from pathlib import Path

from analysis.explainability import (
    ExplainabilityAPI,
    create_explainability_api,
    GradCAMPlusPlus,
    SHAPAnalyzer,
    TemporalAttentionVisualizer,
    DecisionPathTracker,
    NaturalLanguageExplainer,
    ExplainabilityVisualizer
)


def example_single_frame_explanation():
    """Example: Explain a single frame prediction"""
    print("=" * 60)
    print("Example 1: Single Frame Explanation")
    print("=" * 60)

    # Load model (placeholder - replace with actual model)
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 1),
        nn.Sigmoid()
    )
    model.eval()

    # Define feature names
    feature_names = ['speed', 'distance', 'acceleration', 'lighting', 'floor_condition']

    # Create API
    api = create_explainability_api(
        model=model,
        feature_names=feature_names,
        config={'language': 'zh'}
    )

    # Prepare input
    video_input = torch.randn(1, 3, 8, 224, 224)  # (B, C, T, H, W)
    frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    sensor_values = {
        'speed': 18.5,
        'distance': 2.3,
        'acceleration': -1.2,
        'lighting': 150.0,
        'floor_condition': 'dry'
    }

    # Generate explanation
    result = api.explain_single_prediction(
        video_input=video_input,
        frame=frame,
        sensor_values=sensor_values,
        generate_visualization=True
    )

    # Print results
    print(f"\nPrediction: {result['prediction']:.2%}")
    print(f"\nExplanation Summary:")
    print(result['explanation'].summary)
    print(f"\nDetailed Explanation:")
    print(result['explanation'].detailed_explanation)
    print(f"\nKey Frames: {result['key_frames']}")
    print(f"\nDecision Summary:")
    for key, value in result['decision_summary'].items():
        print(f"  {key}: {value}")

    # Save visualization
    if result['visualization'] is not None:
        output_path = "explainability_example.png"
        cv2.imwrite(output_path, cv2.cvtColor(result['visualization'], cv2.COLOR_RGB2BGR))
        print(f"\nVisualization saved to {output_path}")


def example_gradcam_only():
    """Example: Generate Grad-CAM heatmap only"""
    print("\n" + "=" * 60)
    print("Example 2: Grad-CAM Heatmap Generation")
    print("=" * 60)

    # Simple model
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 2)
    )
    model.eval()

    # Create Grad-CAM
    target_layer = model[3]  # Second conv layer
    gradcam = GradCAMPlusPlus(model, target_layer)

    # Generate heatmap
    input_tensor = torch.randn(1, 3, 224, 224)
    heatmap = gradcam.generate_heatmap(input_tensor, target_class=1)

    print(f"Heatmap shape: {heatmap.shape}")
    print(f"Heatmap range: [{heatmap.min():.3f}, {heatmap.max():.3f}]")

    # Visualize
    heatmap_colored = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )
    cv2.imwrite("gradcam_heatmap.png", heatmap_colored)
    print("Heatmap saved to gradcam_heatmap.png")


def example_temporal_attention():
    """Example: Visualize temporal attention"""
    print("\n" + "=" * 60)
    print("Example 3: Temporal Attention Visualization")
    print("=" * 60)

    # Model with temporal processing
    class TemporalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv3d = nn.Conv3d(3, 64, (3, 3, 3), padding=1)
            self.attention = nn.MultiheadAttention(64, 4)
            self.fc = nn.Linear(64, 1)

        def forward(self, x):
            # x: (B, C, T, H, W)
            x = self.conv3d(x)
            B, C, T, H, W = x.shape
            x = x.mean(dim=(3, 4))  # (B, C, T)
            x = x.permute(2, 0, 1)  # (T, B, C)
            x, attn = self.attention(x, x, x)
            x = x.mean(dim=0)  # (B, C)
            x = self.fc(x)
            return x

    model = TemporalModel()
    model.eval()

    # Create visualizer
    temporal_viz = TemporalAttentionVisualizer(model, model.attention)

    # Generate attention
    input_tensor = torch.randn(1, 3, 16, 224, 224)
    attention = temporal_viz.extract_temporal_attention(input_tensor)

    if attention is not None:
        print(f"Temporal attention shape: {attention.shape}")
        print(f"Peak attention at frame: {np.argmax(attention)}")

        # Visualize
        fig = temporal_viz.visualize_temporal_attention(
            input_tensor,
            save_path="temporal_attention.png"
        )
        print("Temporal attention plot saved to temporal_attention.png")


def example_nlg_explanation():
    """Example: Generate natural language explanation"""
    print("\n" + "=" * 60)
    print("Example 4: Natural Language Explanation")
    print("=" * 60)

    # Create explainer
    explainer = NaturalLanguageExplainer(language='zh')

    # Prepare data
    prediction = 0.85
    feature_importances = [
        {'name': 'speed', 'importance': 0.35, 'value': 22.5},
        {'name': 'distance', 'importance': 0.28, 'value': 1.2},
        {'name': 'acceleration', 'importance': 0.20, 'value': -3.5},
        {'name': 'lighting', 'importance': 0.10, 'value': 80.0},
        {'name': 'floor_condition', 'importance': 0.07, 'value': 'wet'}
    ]

    attention_info = {
        'focus_region': '前方中心',
        'detected_objects': ['行人', '障碍物']
    }

    sensor_data = {
        'speed': 22.5,
        'distance': 1.2,
        'acceleration': -3.5
    }

    temporal_info = {
        'peak_time': 2.3
    }

    # Generate explanation
    explanation = explainer.explain_prediction(
        prediction,
        feature_importances,
        attention_info,
        sensor_data,
        temporal_info
    )

    print(f"\nSummary: {explanation.summary}")
    print(f"\nDetailed Explanation:\n{explanation.detailed_explanation}")
    print(f"\nRisk Assessment: {explanation.risk_assessment}")
    print(f"\nRecommendations:")
    for rec in explanation.recommendations:
        print(f"  - {rec}")


def example_decision_path():
    """Example: Track and visualize decision path"""
    print("\n" + "=" * 60)
    print("Example 5: Decision Path Tracking")
    print("=" * 60)

    # Simple model
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 1)
    )
    model.eval()

    # Create tracker
    tracker = DecisionPathTracker(model)

    # Track inference
    input_tensor = torch.randn(1, 3, 224, 224)
    output = tracker.track_inference(input_tensor)

    # Get summary
    summary = tracker.summarize_path()
    print(f"\nDecision Path Summary:")
    print(f"  Total nodes: {summary['total_nodes']}")
    print(f"  Node types: {summary['node_type_counts']}")
    print(f"  Avg activation: {summary['avg_activation']:.3f}")
    print(f"  Max activation: {summary['max_activation']:.3f}")

    # Export
    tracker.export_to_json("decision_path.json")
    print("\nDecision path exported to decision_path.json")

    # Visualize
    tracker.visualize_decision_path("decision_path.png")
    print("Decision path visualization saved to decision_path.png")


def example_video_explanation():
    """Example: Generate explanations for video"""
    print("\n" + "=" * 60)
    print("Example 6: Video Explanation (Placeholder)")
    print("=" * 60)

    print("This example requires an actual video file.")
    print("Usage:")
    print("""
    api = create_explainability_api(model, feature_names)
    api.explain_video_sequence(
        video_path='input.mp4',
        output_path='output_with_explanations.mp4',
        sensor_data=sensor_data_list,
        fps=30
    )
    """)


if __name__ == "__main__":
    print("Explainability Module Examples")
    print("=" * 60)

    # Run examples
    example_single_frame_explanation()
    example_gradcam_only()
    example_temporal_attention()
    example_nlg_explanation()
    example_decision_path()
    example_video_explanation()

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
