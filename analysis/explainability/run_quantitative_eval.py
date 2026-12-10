"""
Main script for running quantitative explainability evaluation
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from analysis.explainability.quantitative_eval import (
    QuantitativeEvaluator,
    save_metrics,
    generate_comparison_table
)
from analysis.explainability.quantitative_visualizer import QuantitativeVisualizer
from analysis.explainability.gradcam import GradCAMPlusPlus
from analysis.explainability.shap_analyzer import SHAPAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_model(model_path: str, device: str) -> nn.Module:
    """Load trained model"""
    logger.info(f"Loading model from {model_path}")

    # This is a placeholder - replace with actual model loading
    # You'll need to import your actual model architecture
    try:
        model = torch.load(model_path, map_location=device)
        model.eval()
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        # Return a dummy model for testing
        logger.warning("Using dummy model for testing")
        return create_dummy_model()


def create_dummy_model():
    """Create a dummy model for testing"""
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
            self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(256, 2)

        def forward(self, x):
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            x = torch.relu(self.conv3(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x

    return DummyModel()


def create_dummy_dataloader(num_samples: int = 10, batch_size: int = 1):
    """Create dummy dataloader for testing"""
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples):
            self.num_samples = num_samples

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            # Random image (3, 224, 224)
            image = torch.randn(3, 224, 224)
            label = torch.randint(0, 2, (1,)).item()
            return image, label

    dataset = DummyDataset(num_samples)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )
    return dataloader


def run_evaluation(
    model_path: str,
    data_path: str,
    output_dir: str,
    num_samples: int = 50,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    Run complete quantitative evaluation

    Args:
        model_path: Path to trained model
        data_path: Path to test dataset
        output_dir: Directory to save results
        num_samples: Number of samples to evaluate
        device: Device to run on
    """
    logger.info("Starting quantitative explainability evaluation")
    logger.info(f"Device: {device}")

    # Create output directories
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    vis_dir = output_path / "visualizations"
    vis_dir.mkdir(exist_ok=True)

    # Load model
    model = load_model(model_path, device)
    model.to(device)
    model.eval()

    # Create dataloader
    # TODO: Replace with actual dataloader
    logger.info("Creating dataloader (using dummy data for testing)")
    dataloader = create_dummy_dataloader(num_samples=num_samples)

    # Initialize evaluator
    evaluator = QuantitativeEvaluator(model, device=device, num_steps=50)

    # Initialize explainers
    logger.info("Initializing explainability methods")

    # Find last conv layer for Grad-CAM++
    target_layer = None
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Conv3d)):
            target_layer = module

    gradcam = GradCAMPlusPlus(model, target_layer)

    # Initialize visualizer
    visualizer = QuantitativeVisualizer(str(vis_dir))

    # Collect metrics and curves
    gradcam_insertion_curves = []
    gradcam_deletion_curves = []

    gradcam_metrics_list = []

    logger.info(f"Evaluating on {num_samples} samples...")

    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx >= num_samples:
            break

        try:
            # Get single sample
            image = images[0:1].to(device)

            # Generate Grad-CAM++ heatmap
            heatmap = gradcam.generate_heatmap(image, normalize=True)

            # Evaluate metrics
            insertion_auc, insertion_curve = evaluator.insertion_score(
                image, heatmap, target_class=None
            )
            deletion_auc, deletion_curve = evaluator.deletion_score(
                image, heatmap, target_class=None
            )
            faithfulness = evaluator.faithfulness_score(
                image, heatmap, target_class=None, num_samples=50
            )
            complexity = evaluator.complexity_score(heatmap)

            gradcam_insertion_curves.append(insertion_curve)
            gradcam_deletion_curves.append(deletion_curve)

            gradcam_metrics_list.append({
                'insertion': insertion_auc,
                'deletion': deletion_auc,
                'faithfulness': faithfulness,
                'complexity': complexity
            })

            if batch_idx % 10 == 0:
                logger.info(f"Processed {batch_idx + 1}/{num_samples} samples")

        except Exception as e:
            logger.warning(f"Error processing sample {batch_idx}: {e}")
            continue

    # Aggregate metrics
    logger.info("Aggregating metrics...")

    avg_gradcam_metrics = {
        'insertion_score': np.mean([m['insertion'] for m in gradcam_metrics_list]),
        'deletion_score': np.mean([m['deletion'] for m in gradcam_metrics_list]),
        'faithfulness': np.mean([m['faithfulness'] for m in gradcam_metrics_list]),
        'complexity': int(np.mean([m['complexity'] for m in gradcam_metrics_list]))
    }

    # Average curves
    avg_insertion_curve = np.mean(gradcam_insertion_curves, axis=0).tolist()
    avg_deletion_curve = np.mean(gradcam_deletion_curves, axis=0).tolist()

    # Create results dictionary
    results = {
        'Grad-CAM++': avg_gradcam_metrics
    }

    # Save metrics to JSON
    metrics_path = output_path / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    # Generate comparison table
    table_path = output_path / "comparison_table.md"
    generate_comparison_table_custom(results, str(table_path))

    # Generate visualizations
    logger.info("Generating visualizations...")

    # Insertion/Deletion curves
    visualizer.plot_insertion_deletion_curves(
        insertion_curves={'Grad-CAM++': avg_insertion_curve},
        deletion_curves={'Grad-CAM++': avg_deletion_curve},
        save_name="insertion_deletion_curves.png"
    )

    # Metrics comparison
    visualizer.plot_metrics_comparison(
        results,
        save_name="metrics_comparison.png"
    )

    # Complexity comparison
    complexity_dict = {name: m['complexity'] for name, m in results.items()}
    visualizer.plot_complexity_comparison(
        complexity_dict,
        save_name="complexity_comparison.png"
    )

    # Generate example heatmaps
    logger.info("Generating example heatmaps...")
    try:
        sample_image, _ = next(iter(dataloader))
        sample_image = sample_image[0:1].to(device)

        heatmap = gradcam.generate_heatmap(sample_image, normalize=True)

        # Convert image to numpy
        img_np = sample_image[0].cpu().permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())

        visualizer.plot_heatmap_examples(
            image=img_np,
            heatmaps={'Grad-CAM++': heatmap},
            save_name="heatmap_example.png"
        )
    except Exception as e:
        logger.warning(f"Error generating heatmap examples: {e}")

    logger.info("=" * 60)
    logger.info("Evaluation complete!")
    logger.info(f"Results saved to: {output_path}")
    logger.info("=" * 60)

    # Print summary
    print("\n" + "=" * 60)
    print("QUANTITATIVE EVALUATION RESULTS")
    print("=" * 60)
    for method_name, metrics in results.items():
        print(f"\n{method_name}:")
        print(f"  Insertion Score:  {metrics['insertion_score']:.4f} (↑)")
        print(f"  Deletion Score:   {metrics['deletion_score']:.4f} (↓)")
        print(f"  Faithfulness:     {metrics['faithfulness']:.4f} (↑)")
        print(f"  Complexity:       {metrics['complexity']} (↓)")
    print("=" * 60 + "\n")


def generate_comparison_table_custom(metrics: Dict, output_path: str):
    """Generate markdown comparison table"""
    lines = [
        "# Explainability Methods Comparison\n",
        "## Quantitative Evaluation Results\n",
        "",
        "| Method      | Insertion↑ | Deletion↓ | Faithfulness↑ | Complexity↓ |",
        "|-------------|-----------|-----------|---------------|-------------|"
    ]

    for method_name, m in metrics.items():
        line = f"| {method_name:<11} | {m['insertion_score']:.4f}    | {m['deletion_score']:.4f}    | {m['faithfulness']:.4f}      | {m['complexity']:<11} |"
        lines.append(line)

    lines.extend([
        "",
        "## Metric Descriptions",
        "",
        "- **Insertion Score (↑)**: AUC of prediction confidence when progressively adding features by importance. Higher is better.",
        "- **Deletion Score (↓)**: AUC of prediction confidence when progressively removing features by importance. Lower is better.",
        "- **Faithfulness (↑)**: Spearman correlation between explanation weights and actual feature importance. Higher is better.",
        "- **Complexity (↓)**: Number of significant non-zero weights in explanation. Lower is better (simpler).",
        ""
    ])

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    logger.info(f"Comparison table saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Quantitative Explainability Evaluation"
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default='models/collision_detector.pth',
        help='Path to trained model'
    )
    parser.add_argument(
        '--data_path',
        type=str,
        default='data/test',
        help='Path to test dataset'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='results/explainability',
        help='Directory to save results'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=50,
        help='Number of samples to evaluate'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to run on'
    )

    args = parser.parse_args()

    run_evaluation(
        model_path=args.model_path,
        data_path=args.data_path,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        device=args.device
    )


if __name__ == '__main__':
    main()
