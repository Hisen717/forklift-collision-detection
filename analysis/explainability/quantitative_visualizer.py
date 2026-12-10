"""
Visualization tools for quantitative explainability evaluation
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # Support Chinese
plt.rcParams['axes.unicode_minus'] = False


class QuantitativeVisualizer:
    """Visualizer for quantitative explainability metrics"""

    def __init__(self, output_dir: str):
        """
        Initialize visualizer

        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_insertion_deletion_curves(
        self,
        insertion_curves: Dict[str, List[float]],
        deletion_curves: Dict[str, List[float]],
        save_name: str = "insertion_deletion_curves.png"
    ):
        """
        Plot insertion and deletion curves for multiple methods

        Args:
            insertion_curves: Dict mapping method names to insertion curves
            deletion_curves: Dict mapping method names to deletion curves
            save_name: Filename to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Insertion curves
        for method_name, curve in insertion_curves.items():
            steps = np.linspace(0, 100, len(curve))
            ax1.plot(steps, curve, marker='o', markersize=3, label=method_name, linewidth=2)

        ax1.set_xlabel('Percentage of Features Inserted (%)', fontsize=12)
        ax1.set_ylabel('Prediction Confidence', fontsize=12)
        ax1.set_title('Insertion Score (Higher is Better)', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 100)
        ax1.set_ylim(0, 1)

        # Deletion curves
        for method_name, curve in deletion_curves.items():
            steps = np.linspace(0, 100, len(curve))
            ax2.plot(steps, curve, marker='s', markersize=3, label=method_name, linewidth=2)

        ax2.set_xlabel('Percentage of Features Deleted (%)', fontsize=12)
        ax2.set_ylabel('Prediction Confidence', fontsize=12)
        ax2.set_title('Deletion Score (Lower is Better)', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 1)

        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Insertion/Deletion curves saved to {save_path}")

    def plot_metrics_comparison(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        save_name: str = "metrics_comparison.png"
    ):
        """
        Plot bar chart comparing all metrics across methods

        Args:
            metrics_dict: Dict mapping method names to metric dictionaries
            save_name: Filename to save plot
        """
        methods = list(metrics_dict.keys())
        metric_names = ['Insertion↑', 'Deletion↓', 'Faithfulness↑']

        # Prepare data
        insertion_scores = [metrics_dict[m]['insertion_score'] for m in methods]
        deletion_scores = [metrics_dict[m]['deletion_score'] for m in methods]
        faithfulness_scores = [metrics_dict[m]['faithfulness'] for m in methods]

        # Normalize deletion (invert so higher is better for visualization)
        deletion_scores_norm = [1 - d for d in deletion_scores]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Insertion
        ax1 = axes[0]
        bars1 = ax1.bar(methods, insertion_scores, color=['#3498db', '#e74c3c'], alpha=0.8)
        ax1.set_ylabel('Score', fontsize=12)
        ax1.set_title('Insertion Score (↑)', fontsize=13, fontweight='bold')
        ax1.set_ylim(0, 1)
        ax1.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=10)

        # Deletion (inverted for visualization)
        ax2 = axes[1]
        bars2 = ax2.bar(methods, deletion_scores_norm, color=['#3498db', '#e74c3c'], alpha=0.8)
        ax2.set_ylabel('Score (1 - Deletion)', fontsize=12)
        ax2.set_title('Deletion Score (↓, inverted)', fontsize=13, fontweight='bold')
        ax2.set_ylim(0, 1)
        ax2.grid(axis='y', alpha=0.3)

        for bar, orig_val in zip(bars2, deletion_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{orig_val:.3f}',
                    ha='center', va='bottom', fontsize=10)

        # Faithfulness
        ax3 = axes[2]
        bars3 = ax3.bar(methods, faithfulness_scores, color=['#3498db', '#e74c3c'], alpha=0.8)
        ax3.set_ylabel('Correlation', fontsize=12)
        ax3.set_title('Faithfulness (↑)', fontsize=13, fontweight='bold')
        ax3.set_ylim(-1, 1)
        ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax3.grid(axis='y', alpha=0.3)

        for bar in bars3:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom' if height > 0 else 'top', fontsize=10)

        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Metrics comparison saved to {save_path}")

    def plot_complexity_comparison(
        self,
        complexity_dict: Dict[str, int],
        save_name: str = "complexity_comparison.png"
    ):
        """
        Plot complexity comparison

        Args:
            complexity_dict: Dict mapping method names to complexity scores
            save_name: Filename to save plot
        """
        methods = list(complexity_dict.keys())
        complexities = list(complexity_dict.values())

        fig, ax = plt.subplots(figsize=(8, 6))

        bars = ax.bar(methods, complexities, color=['#3498db', '#e74c3c'], alpha=0.8)
        ax.set_ylabel('Number of Significant Features', fontsize=12)
        ax.set_title('Complexity Score (Lower is Better)', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=11)

        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Complexity comparison saved to {save_path}")

    def plot_heatmap_examples(
        self,
        image: np.ndarray,
        heatmaps: Dict[str, np.ndarray],
        save_name: str = "heatmap_examples.png"
    ):
        """
        Plot example heatmaps from different methods

        Args:
            image: Original image (H, W, 3)
            heatmaps: Dict mapping method names to heatmaps
            save_name: Filename to save plot
        """
        num_methods = len(heatmaps)
        fig, axes = plt.subplots(1, num_methods + 1, figsize=(5 * (num_methods + 1), 5))

        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # Heatmaps
        for idx, (method_name, heatmap) in enumerate(heatmaps.items(), 1):
            im = axes[idx].imshow(heatmap, cmap='jet', vmin=0, vmax=1)
            axes[idx].set_title(f'{method_name}', fontsize=12, fontweight='bold')
            axes[idx].axis('off')

            # Add colorbar
            plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)

        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Heatmap examples saved to {save_path}")

    def plot_shap_feature_importance(
        self,
        feature_names: List[str],
        shap_values: np.ndarray,
        top_k: int = 10,
        save_name: str = "shap_feature_importance.png"
    ):
        """
        Plot SHAP feature importance bar chart

        Args:
            feature_names: List of feature names
            shap_values: SHAP values array
            top_k: Number of top features to show
            save_name: Filename to save plot
        """
        # Calculate mean absolute SHAP values
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        # Get top-k features
        top_indices = np.argsort(mean_abs_shap)[-top_k:][::-1]
        top_features = [feature_names[i] for i in top_indices]
        top_values = mean_abs_shap[top_indices]

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))

        colors = ['#e74c3c' if v > 0 else '#3498db' for v in top_values]
        bars = ax.barh(range(len(top_features)), top_values, color=colors, alpha=0.8)

        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features, fontsize=11)
        ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
        ax.set_title(f'Top {top_k} Feature Importance (SHAP)', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top_values)):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f' {val:.3f}',
                   ha='left', va='center', fontsize=9)

        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"SHAP feature importance saved to {save_path}")
