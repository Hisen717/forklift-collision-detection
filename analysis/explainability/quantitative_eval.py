"""
Quantitative Evaluation for Explainability Methods
Implements Insertion, Deletion, Faithfulness, and Complexity metrics
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import logging
from tqdm import tqdm
from scipy.stats import spearmanr
import json

logger = logging.getLogger(__name__)


@dataclass
class ExplainabilityMetrics:
    """Container for explainability evaluation metrics"""
    insertion_score: float
    deletion_score: float
    faithfulness: float
    complexity: int
    method_name: str

    def to_dict(self) -> Dict:
        return {
            'method': self.method_name,
            'insertion_score': float(self.insertion_score),
            'deletion_score': float(self.deletion_score),
            'faithfulness': float(self.faithfulness),
            'complexity': int(self.complexity)
        }


class QuantitativeEvaluator:
    """
    Quantitative evaluator for explainability methods
    Implements objective metrics: Insertion, Deletion, Faithfulness, Complexity
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        num_steps: int = 50
    ):
        """
        Initialize evaluator

        Args:
            model: PyTorch model to evaluate
            device: Device to run evaluation on
            num_steps: Number of steps for insertion/deletion curves
        """
        self.model = model
        self.model.eval()
        self.device = device
        self.model.to(device)
        self.num_steps = num_steps

    def insertion_score(
        self,
        input_tensor: torch.Tensor,
        importance_map: np.ndarray,
        target_class: Optional[int] = None,
        baseline_value: float = 0.0
    ) -> Tuple[float, List[float]]:
        """
        Calculate Insertion Score (AUC)
        Measures how quickly prediction confidence increases when adding features
        by importance order (high to low)

        Args:
            input_tensor: Original input tensor (1, C, H, W) or (1, C, T, H, W)
            importance_map: Importance map from explainability method (H, W) or (T, H, W)
            target_class: Target class index
            baseline_value: Value to use for masked pixels

        Returns:
            Tuple of (AUC score, probability curve)
        """
        self.model.eval()

        with torch.no_grad():
            # Get original prediction
            input_tensor = input_tensor.to(self.device)
            output = self.model(input_tensor)

            if target_class is None:
                target_class = output.argmax(dim=1).item()

            probs = F.softmax(output, dim=1)
            original_prob = probs[0, target_class].item()

            # Flatten importance map and input
            importance_flat = importance_map.flatten()

            # Get indices sorted by importance (high to low)
            sorted_indices = np.argsort(importance_flat)[::-1]

            # Start with baseline (all masked)
            masked_input = torch.full_like(input_tensor, baseline_value)

            # Progressively insert features
            prob_curve = [0.0]  # Start with baseline prediction

            # Get baseline prediction
            baseline_output = self.model(masked_input)
            baseline_probs = F.softmax(baseline_output, dim=1)
            prob_curve[0] = baseline_probs[0, target_class].item()

            step_size = max(1, len(sorted_indices) // self.num_steps)

            for step in range(1, self.num_steps + 1):
                # Calculate how many pixels to insert
                num_pixels = min(step * step_size, len(sorted_indices))
                indices_to_insert = sorted_indices[:num_pixels]

                # Create mask
                mask = np.zeros_like(importance_flat, dtype=bool)
                mask[indices_to_insert] = True
                mask = mask.reshape(importance_map.shape)

                # Apply mask to input
                masked_input = self._apply_mask(input_tensor, mask, baseline_value)

                # Get prediction
                output = self.model(masked_input)
                probs = F.softmax(output, dim=1)
                prob = probs[0, target_class].item()
                prob_curve.append(prob)

            # Calculate AUC (normalized)
            auc = np.trapz(prob_curve, dx=1.0 / self.num_steps)

        return auc, prob_curve

    def deletion_score(
        self,
        input_tensor: torch.Tensor,
        importance_map: np.ndarray,
        target_class: Optional[int] = None,
        baseline_value: float = 0.0
    ) -> Tuple[float, List[float]]:
        """
        Calculate Deletion Score (AUC)
        Measures how quickly prediction confidence decreases when removing features
        by importance order (high to low)

        Args:
            input_tensor: Original input tensor
            importance_map: Importance map from explainability method
            target_class: Target class index
            baseline_value: Value to use for masked pixels

        Returns:
            Tuple of (AUC score, probability curve)
        """
        self.model.eval()

        with torch.no_grad():
            # Get original prediction
            input_tensor = input_tensor.to(self.device)
            output = self.model(input_tensor)

            if target_class is None:
                target_class = output.argmax(dim=1).item()

            probs = F.softmax(output, dim=1)
            original_prob = probs[0, target_class].item()

            # Flatten importance map
            importance_flat = importance_map.flatten()

            # Get indices sorted by importance (high to low)
            sorted_indices = np.argsort(importance_flat)[::-1]

            # Start with original input
            prob_curve = [original_prob]

            step_size = max(1, len(sorted_indices) // self.num_steps)

            for step in range(1, self.num_steps + 1):
                # Calculate how many pixels to delete
                num_pixels = min(step * step_size, len(sorted_indices))
                indices_to_delete = sorted_indices[:num_pixels]

                # Create mask (True = keep, False = delete)
                mask = np.ones_like(importance_flat, dtype=bool)
                mask[indices_to_delete] = False
                mask = mask.reshape(importance_map.shape)

                # Apply mask to input
                masked_input = self._apply_mask(input_tensor, mask, baseline_value)

                # Get prediction
                output = self.model(masked_input)
                probs = F.softmax(output, dim=1)
                prob = probs[0, target_class].item()
                prob_curve.append(prob)

            # Calculate AUC (normalized)
            auc = np.trapz(prob_curve, dx=1.0 / self.num_steps)

        return auc, prob_curve

    def faithfulness_score(
        self,
        input_tensor: torch.Tensor,
        importance_map: np.ndarray,
        target_class: Optional[int] = None,
        num_samples: int = 100
    ) -> float:
        """
        Calculate Faithfulness Score using Spearman correlation
        Measures correlation between explanation weights and actual feature importance

        Args:
            input_tensor: Original input tensor
            importance_map: Importance map from explainability method
            target_class: Target class index
            num_samples: Number of random samples for correlation

        Returns:
            Spearman correlation coefficient
        """
        self.model.eval()

        with torch.no_grad():
            # Get original prediction
            input_tensor = input_tensor.to(self.device)
            output = self.model(input_tensor)

            if target_class is None:
                target_class = output.argmax(dim=1).item()

            probs = F.softmax(output, dim=1)
            original_prob = probs[0, target_class].item()

            # Flatten importance map
            importance_flat = importance_map.flatten()

            # Sample random features
            num_features = len(importance_flat)
            sample_indices = np.random.choice(
                num_features,
                min(num_samples, num_features),
                replace=False
            )

            explanation_weights = []
            actual_importance = []

            for idx in sample_indices:
                # Get explanation weight
                exp_weight = importance_flat[idx]
                explanation_weights.append(exp_weight)

                # Calculate actual importance by masking this feature
                mask = np.ones_like(importance_flat, dtype=bool)
                mask[idx] = False
                mask = mask.reshape(importance_map.shape)

                masked_input = self._apply_mask(input_tensor, mask, 0.0)
                output = self.model(masked_input)
                probs = F.softmax(output, dim=1)
                masked_prob = probs[0, target_class].item()

                # Actual importance = change in prediction
                actual_imp = abs(original_prob - masked_prob)
                actual_importance.append(actual_imp)

            # Calculate Spearman correlation
            if len(explanation_weights) > 1:
                correlation, _ = spearmanr(explanation_weights, actual_importance)
                if np.isnan(correlation):
                    correlation = 0.0
            else:
                correlation = 0.0

        return float(correlation)

    def complexity_score(self, importance_map: np.ndarray, threshold: float = 0.1) -> int:
        """
        Calculate Complexity Score
        Counts number of non-zero (significant) weights in explanation

        Args:
            importance_map: Importance map from explainability method
            threshold: Threshold for considering a weight as significant

        Returns:
            Number of significant weights
        """
        # Normalize importance map
        if importance_map.max() > 0:
            normalized = importance_map / importance_map.max()
        else:
            normalized = importance_map

        # Count significant weights
        num_significant = np.sum(normalized > threshold)

        return int(num_significant)

    def _apply_mask(
        self,
        input_tensor: torch.Tensor,
        mask: np.ndarray,
        baseline_value: float = 0.0
    ) -> torch.Tensor:
        """
        Apply mask to input tensor

        Args:
            input_tensor: Input tensor (1, C, H, W) or (1, C, T, H, W)
            mask: Boolean mask (H, W) or (T, H, W)
            baseline_value: Value for masked regions

        Returns:
            Masked input tensor
        """
        import cv2

        masked_input = input_tensor.clone()

        # Handle different input shapes
        if len(input_tensor.shape) == 4:  # (B, C, H, W)
            target_h, target_w = input_tensor.shape[2], input_tensor.shape[3]

            # Resize mask to match input size if needed
            if mask.shape != (target_h, target_w):
                mask = cv2.resize(mask.astype(np.float32), (target_w, target_h))
                mask = mask.astype(bool)

            # Expand mask to match channels
            mask_expanded = torch.from_numpy(mask).float().to(self.device)
            mask_expanded = mask_expanded.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            mask_expanded = mask_expanded.expand_as(input_tensor)

            masked_input = torch.where(
                mask_expanded.bool(),
                input_tensor,
                torch.full_like(input_tensor, baseline_value)
            )

        elif len(input_tensor.shape) == 5:  # (B, C, T, H, W)
            target_h, target_w = input_tensor.shape[3], input_tensor.shape[4]

            # Expand mask to match channels and batch
            if len(mask.shape) == 2:  # (H, W) - apply to all frames
                # Resize mask if needed
                if mask.shape != (target_h, target_w):
                    mask = cv2.resize(mask.astype(np.float32), (target_w, target_h))
                    mask = mask.astype(bool)

                mask_expanded = torch.from_numpy(mask).float().to(self.device)
                mask_expanded = mask_expanded.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1, 1, 1, H, W)
            else:  # (T, H, W)
                # Resize each frame if needed
                if mask.shape[1:] != (target_h, target_w):
                    resized_frames = []
                    for t in range(mask.shape[0]):
                        frame = cv2.resize(mask[t].astype(np.float32), (target_w, target_h))
                        resized_frames.append(frame)
                    mask = np.stack(resized_frames).astype(bool)

                mask_expanded = torch.from_numpy(mask).float().to(self.device)
                mask_expanded = mask_expanded.unsqueeze(0).unsqueeze(0)  # (1, 1, T, H, W)

            mask_expanded = mask_expanded.expand_as(input_tensor)

            masked_input = torch.where(
                mask_expanded.bool(),
                input_tensor,
                torch.full_like(input_tensor, baseline_value)
            )

        return masked_input

    def evaluate_method(
        self,
        input_tensor: torch.Tensor,
        importance_map: np.ndarray,
        method_name: str,
        target_class: Optional[int] = None
    ) -> ExplainabilityMetrics:
        """
        Evaluate an explainability method with all metrics

        Args:
            input_tensor: Input tensor
            importance_map: Importance map from explainability method
            method_name: Name of the method (e.g., "Grad-CAM++", "SHAP")
            target_class: Target class index

        Returns:
            ExplainabilityMetrics object
        """
        logger.info(f"Evaluating {method_name}...")

        # Calculate all metrics
        insertion_auc, _ = self.insertion_score(input_tensor, importance_map, target_class)
        deletion_auc, _ = self.deletion_score(input_tensor, importance_map, target_class)
        faithfulness = self.faithfulness_score(input_tensor, importance_map, target_class)
        complexity = self.complexity_score(importance_map)

        metrics = ExplainabilityMetrics(
            insertion_score=insertion_auc,
            deletion_score=deletion_auc,
            faithfulness=faithfulness,
            complexity=complexity,
            method_name=method_name
        )

        logger.info(f"{method_name} - Insertion: {insertion_auc:.4f}, "
                   f"Deletion: {deletion_auc:.4f}, "
                   f"Faithfulness: {faithfulness:.4f}, "
                   f"Complexity: {complexity}")

        return metrics

    def evaluate_on_dataset(
        self,
        dataloader,
        gradcam_explainer,
        shap_explainer,
        max_samples: Optional[int] = None
    ) -> Dict[str, ExplainabilityMetrics]:
        """
        Evaluate both Grad-CAM++ and SHAP on a dataset

        Args:
            dataloader: DataLoader with test samples
            gradcam_explainer: GradCAMPlusPlus instance
            shap_explainer: SHAPAnalyzer instance
            max_samples: Maximum number of samples to evaluate

        Returns:
            Dictionary with aggregated metrics for each method
        """
        gradcam_metrics_list = []
        shap_metrics_list = []

        num_samples = 0

        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            if max_samples and num_samples >= max_samples:
                break

            # Extract input
            if isinstance(batch, (list, tuple)):
                input_tensor = batch[0]
            else:
                input_tensor = batch

            # Ensure batch size = 1
            if input_tensor.shape[0] > 1:
                input_tensor = input_tensor[:1]

            try:
                # Generate Grad-CAM++ heatmap
                gradcam_heatmap = gradcam_explainer.generate_heatmap(
                    input_tensor.to(self.device),
                    normalize=True
                )

                # Evaluate Grad-CAM++
                gradcam_metrics = self.evaluate_method(
                    input_tensor,
                    gradcam_heatmap,
                    "Grad-CAM++",
                    target_class=None
                )
                gradcam_metrics_list.append(gradcam_metrics)

                # Generate SHAP importance (for image data, use pixel-level importance)
                # Note: This is a simplified version - actual SHAP for images may differ
                # For now, we'll use a placeholder or skip SHAP for image data
                # In practice, you'd need to adapt SHAP for your specific input format

                num_samples += 1

            except Exception as e:
                logger.warning(f"Error processing sample {batch_idx}: {e}")
                continue

        # Aggregate metrics
        def aggregate_metrics(metrics_list: List[ExplainabilityMetrics], method_name: str):
            if not metrics_list:
                return None

            return ExplainabilityMetrics(
                insertion_score=np.mean([m.insertion_score for m in metrics_list]),
                deletion_score=np.mean([m.deletion_score for m in metrics_list]),
                faithfulness=np.mean([m.faithfulness for m in metrics_list]),
                complexity=int(np.mean([m.complexity for m in metrics_list])),
                method_name=method_name
            )

        results = {}

        if gradcam_metrics_list:
            results['Grad-CAM++'] = aggregate_metrics(gradcam_metrics_list, 'Grad-CAM++')

        if shap_metrics_list:
            results['SHAP'] = aggregate_metrics(shap_metrics_list, 'SHAP')

        return results


def save_metrics(metrics: Dict[str, ExplainabilityMetrics], output_path: str):
    """Save metrics to JSON file"""
    metrics_dict = {name: m.to_dict() for name, m in metrics.items()}

    with open(output_path, 'w') as f:
        json.dump(metrics_dict, indent=2, fp=f)

    logger.info(f"Metrics saved to {output_path}")


def generate_comparison_table(
    metrics: Dict[str, ExplainabilityMetrics],
    output_path: str
):
    """
    Generate markdown comparison table

    Args:
        metrics: Dictionary of metrics for each method
        output_path: Path to save markdown table
    """
    lines = [
        "# Explainability Methods Comparison\n",
        "## Quantitative Evaluation Results\n",
        "",
        "| Method      | Insertion↑ | Deletion↓ | Faithfulness↑ | Complexity↓ |",
        "|-------------|-----------|-----------|---------------|-------------|"
    ]

    for method_name, m in metrics.items():
        line = f"| {method_name:<11} | {m.insertion_score:.4f}    | {m.deletion_score:.4f}    | {m.faithfulness:.4f}      | {m.complexity:<11} |"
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

