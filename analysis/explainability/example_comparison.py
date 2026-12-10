"""
Example script demonstrating Grad-CAM++ vs SHAP comparison
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import logging

from quantitative_eval import QuantitativeEvaluator, ExplainabilityMetrics
from quantitative_visualizer import QuantitativeVisualizer
from gradcam import GradCAMPlusPlus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_model():
    """Create a sample CNN model for demonstration"""
    class SampleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1)
            )
            self.classifier = nn.Linear(256, 2)

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

    return SampleCNN()


def generate_synthetic_importance_map(shape, method='gradcam'):
    """
    Generate synthetic importance map for demonstration

    Args:
        shape: Shape of the importance map (H, W)
        method: 'gradcam' or 'shap'

    Returns:
        Synthetic importance map
    """
    H, W = shape

    if method == 'gradcam':
        # Grad-CAM tends to have smoother, more localized attention
        center_h, center_w = H // 2, W // 2
        y, x = np.ogrid[:H, :W]

        # Create Gaussian-like attention
        sigma = min(H, W) / 4
        importance = np.exp(-((x - center_w)**2 + (y - center_h)**2) / (2 * sigma**2))

        # Add some noise
        importance += np.random.randn(H, W) * 0.1
        importance = np.clip(importance, 0, 1)

    elif method == 'shap':
        # SHAP tends to have more fine-grained, pixel-level importance
        importance = np.random.rand(H, W)

        # Add some structure (multiple regions of interest)
        for _ in range(3):
            center_h = np.random.randint(H // 4, 3 * H // 4)
            center_w = np.random.randint(W // 4, 3 * W // 4)
            y, x = np.ogrid[:H, :W]
            sigma = min(H, W) / 8
            region = np.exp(-((x - center_w)**2 + (y - center_h)**2) / (2 * sigma**2))
            importance += region * 0.5

        importance = np.clip(importance, 0, 1)

    # Normalize
    if importance.max() > 0:
        importance = importance / importance.max()

    return importance


def compare_methods_example():
    """
    Example: Compare Grad-CAM++ and SHAP on synthetic data
    """
    logger.info("=" * 60)
    logger.info("Grad-CAM++ vs SHAP Comparison Example")
    logger.info("=" * 60)

    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device: {device}")

    # Create model
    model = create_sample_model()
    model.to(device)
    model.eval()

    # Create evaluator
    evaluator = QuantitativeEvaluator(model, device=device, num_steps=50)

    # Create visualizer
    output_dir = Path('results/explainability/comparison_example')
    visualizer = QuantitativeVisualizer(str(output_dir))

    # Generate sample input
    input_tensor = torch.randn(1, 3, 224, 224).to(device)

    # Initialize Grad-CAM++
    target_layer = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module

    gradcam = GradCAMPlusPlus(model, target_layer)

    # Generate heatmaps
    logger.info("\nGenerating Grad-CAM++ heatmap...")
    gradcam_heatmap = gradcam.generate_heatmap(input_tensor, normalize=True)

    logger.info("Generating synthetic SHAP importance map...")
    # For demonstration, use synthetic SHAP map
    # In practice, you would use actual SHAP analysis
    shap_heatmap = generate_synthetic_importance_map(
        gradcam_heatmap.shape,
        method='shap'
    )

    # Evaluate both methods
    logger.info("\n" + "=" * 60)
    logger.info("Evaluating Grad-CAM++...")
    logger.info("=" * 60)

    gradcam_insertion_auc, gradcam_insertion_curve = evaluator.insertion_score(
        input_tensor, gradcam_heatmap
    )
    gradcam_deletion_auc, gradcam_deletion_curve = evaluator.deletion_score(
        input_tensor, gradcam_heatmap
    )
    gradcam_faithfulness = evaluator.faithfulness_score(
        input_tensor, gradcam_heatmap, num_samples=50
    )
    gradcam_complexity = evaluator.complexity_score(gradcam_heatmap)

    logger.info(f"Insertion Score:  {gradcam_insertion_auc:.4f}")
    logger.info(f"Deletion Score:   {gradcam_deletion_auc:.4f}")
    logger.info(f"Faithfulness:     {gradcam_faithfulness:.4f}")
    logger.info(f"Complexity:       {gradcam_complexity}")

    logger.info("\n" + "=" * 60)
    logger.info("Evaluating SHAP...")
    logger.info("=" * 60)

    shap_insertion_auc, shap_insertion_curve = evaluator.insertion_score(
        input_tensor, shap_heatmap
    )
    shap_deletion_auc, shap_deletion_curve = evaluator.deletion_score(
        input_tensor, shap_heatmap
    )
    shap_faithfulness = evaluator.faithfulness_score(
        input_tensor, shap_heatmap, num_samples=50
    )
    shap_complexity = evaluator.complexity_score(shap_heatmap)

    logger.info(f"Insertion Score:  {shap_insertion_auc:.4f}")
    logger.info(f"Deletion Score:   {shap_deletion_auc:.4f}")
    logger.info(f"Faithfulness:     {shap_faithfulness:.4f}")
    logger.info(f"Complexity:       {shap_complexity}")

    # Create results dictionary
    results = {
        'Grad-CAM++': {
            'insertion_score': gradcam_insertion_auc,
            'deletion_score': gradcam_deletion_auc,
            'faithfulness': gradcam_faithfulness,
            'complexity': gradcam_complexity
        },
        'SHAP': {
            'insertion_score': shap_insertion_auc,
            'deletion_score': shap_deletion_auc,
            'faithfulness': shap_faithfulness,
            'complexity': shap_complexity
        }
    }

    # Generate visualizations
    logger.info("\n" + "=" * 60)
    logger.info("Generating visualizations...")
    logger.info("=" * 60)

    # Insertion/Deletion curves
    visualizer.plot_insertion_deletion_curves(
        insertion_curves={
            'Grad-CAM++': gradcam_insertion_curve,
            'SHAP': shap_insertion_curve
        },
        deletion_curves={
            'Grad-CAM++': gradcam_deletion_curve,
            'SHAP': shap_deletion_curve
        },
        save_name='comparison_curves.png'
    )

    # Metrics comparison
    visualizer.plot_metrics_comparison(
        results,
        save_name='comparison_metrics.png'
    )

    # Complexity comparison
    visualizer.plot_complexity_comparison(
        {
            'Grad-CAM++': gradcam_complexity,
            'SHAP': shap_complexity
        },
        save_name='comparison_complexity.png'
    )

    # Heatmap comparison
    img_np = input_tensor[0].cpu().permute(1, 2, 0).numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())

    visualizer.plot_heatmap_examples(
        image=img_np,
        heatmaps={
            'Grad-CAM++': gradcam_heatmap,
            'SHAP': shap_heatmap
        },
        save_name='comparison_heatmaps.png'
    )

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 60)

    print("\n| Metric          | Grad-CAM++ | SHAP      | Winner    |")
    print("|-----------------|-----------|-----------|-----------|")

    # Insertion (higher is better)
    winner = "SHAP" if shap_insertion_auc > gradcam_insertion_auc else "Grad-CAM++"
    print(f"| Insertion (↑)   | {gradcam_insertion_auc:.4f}    | {shap_insertion_auc:.4f}    | {winner:<9} |")

    # Deletion (lower is better)
    winner = "SHAP" if shap_deletion_auc < gradcam_deletion_auc else "Grad-CAM++"
    print(f"| Deletion (↓)    | {gradcam_deletion_auc:.4f}    | {shap_deletion_auc:.4f}    | {winner:<9} |")

    # Faithfulness (higher is better)
    winner = "SHAP" if shap_faithfulness > gradcam_faithfulness else "Grad-CAM++"
    print(f"| Faithfulness (↑)| {gradcam_faithfulness:.4f}    | {shap_faithfulness:.4f}    | {winner:<9} |")

    # Complexity (lower is better)
    winner = "SHAP" if shap_complexity < gradcam_complexity else "Grad-CAM++"
    print(f"| Complexity (↓)  | {gradcam_complexity:<9} | {shap_complexity:<9} | {winner:<9} |")

    logger.info(f"\nResults saved to: {output_dir}")
    logger.info("=" * 60)


if __name__ == '__main__':
    compare_methods_example()
