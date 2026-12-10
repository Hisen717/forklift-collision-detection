"""
Temporal Attention Visualizer
Visualizes attention weights over time for temporal models
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import cv2
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class TemporalAttentionVisualizer:
    """
    Visualizes temporal attention patterns in video sequences
    Shows which frames/moments are most important for decisions
    """

    def __init__(self, model: nn.Module, attention_layer: Optional[nn.Module] = None):
        """
        Initialize temporal attention visualizer

        Args:
            model: PyTorch model with temporal attention
            attention_layer: Attention layer to visualize (if None, will search for it)
        """
        self.model = model
        self.model.eval()

        # Find attention layer if not specified
        if attention_layer is None:
            attention_layer = self._find_attention_layer()

        self.attention_layer = attention_layer
        self.attention_weights = None

        # Register hook
        if self.attention_layer is not None:
            self._register_hook()

    def _find_attention_layer(self) -> Optional[nn.Module]:
        """Find attention layer in model"""
        for name, module in self.model.named_modules():
            if 'attention' in name.lower() or isinstance(module, nn.MultiheadAttention):
                logger.info(f"Found attention layer: {name}")
                return module
        return None

    def _register_hook(self):
        """Register forward hook to capture attention weights"""
        def forward_hook(module, input, output):
            # Handle different attention output formats
            if isinstance(output, tuple):
                # MultiheadAttention returns (output, attention_weights)
                if len(output) > 1:
                    self.attention_weights = output[1].detach()
            else:
                self.attention_weights = output.detach()

        self.attention_layer.register_forward_hook(forward_hook)

    def extract_temporal_attention(
        self,
        input_tensor: torch.Tensor,
        return_weights: bool = True
    ) -> Optional[np.ndarray]:
        """
        Extract temporal attention weights

        Args:
            input_tensor: Input tensor (B, C, T, H, W)
            return_weights: Whether to return attention weights

        Returns:
            Attention weights array (T,) or (T, T) for self-attention
        """
        with torch.no_grad():
            _ = self.model(input_tensor)

        if self.attention_weights is None:
            logger.warning("No attention weights captured")
            return None

        # Process attention weights
        weights = self.attention_weights.cpu().numpy()

        # Average over batch and heads if present
        while len(weights.shape) > 2:
            weights = weights.mean(axis=0)

        # If self-attention (T, T), average to get per-frame importance
        if len(weights.shape) == 2 and weights.shape[0] == weights.shape[1]:
            # Average attention received by each frame
            frame_importance = weights.mean(axis=0)
        else:
            frame_importance = weights.squeeze()

        # Normalize
        if frame_importance.max() > 0:
            frame_importance = frame_importance / frame_importance.max()

        return frame_importance

    def visualize_temporal_attention(
        self,
        input_tensor: torch.Tensor,
        frame_timestamps: Optional[List[float]] = None,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Visualize temporal attention as a line plot

        Args:
            input_tensor: Input tensor (B, C, T, H, W)
            frame_timestamps: Timestamps for each frame (optional)
            save_path: Path to save figure (optional)

        Returns:
            Matplotlib figure
        """
        attention = self.extract_temporal_attention(input_tensor)

        if attention is None:
            raise ValueError("Could not extract attention weights")

        num_frames = len(attention)

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 4))

        # X-axis
        if frame_timestamps is not None:
            x = frame_timestamps[:num_frames]
            ax.set_xlabel('Time (s)')
        else:
            x = np.arange(num_frames)
            ax.set_xlabel('Frame Index')

        # Plot attention
        ax.plot(x, attention, linewidth=2, color='#2E86AB')
        ax.fill_between(x, attention, alpha=0.3, color='#2E86AB')

        # Highlight peak attention
        peak_idx = np.argmax(attention)
        ax.scatter([x[peak_idx]], [attention[peak_idx]],
                  color='red', s=100, zorder=5, label='Peak Attention')

        ax.set_ylabel('Attention Weight')
        ax.set_title('Temporal Attention Pattern')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig

    def create_temporal_heatmap(
        self,
        input_tensor: torch.Tensor,
        frames: List[np.ndarray],
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Create a temporal heatmap showing attention over frames

        Args:
            input_tensor: Input tensor (B, C, T, H, W)
            frames: List of video frames as numpy arrays
            save_path: Path to save visualization

        Returns:
            Heatmap visualization as numpy array
        """
        attention = self.extract_temporal_attention(input_tensor)

        if attention is None:
            raise ValueError("Could not extract attention weights")

        num_frames = min(len(attention), len(frames))

        # Create visualization
        frame_height = frames[0].shape[0]
        frame_width = frames[0].shape[1]
        bar_height = 30

        # Create canvas
        canvas = np.zeros((frame_height + bar_height, frame_width * num_frames, 3), dtype=np.uint8)

        # Place frames
        for i in range(num_frames):
            frame = frames[i]
            if frame.shape[:2] != (frame_height, frame_width):
                frame = cv2.resize(frame, (frame_width, frame_height))

            # Apply attention-based brightness
            alpha = 0.3 + 0.7 * attention[i]
            frame = (frame * alpha).astype(np.uint8)

            # Place frame
            x_start = i * frame_width
            canvas[:frame_height, x_start:x_start + frame_width] = frame

            # Draw attention bar
            bar_width = int(frame_width * attention[i])
            color = self._attention_to_color(attention[i])
            cv2.rectangle(
                canvas,
                (x_start, frame_height),
                (x_start + bar_width, frame_height + bar_height),
                color,
                -1
            )

            # Add frame number
            cv2.putText(
                canvas,
                f"F{i}",
                (x_start + 5, frame_height + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

        return canvas

    def _attention_to_color(self, attention: float) -> Tuple[int, int, int]:
        """Convert attention weight to color (blue to red)"""
        # Blue (low) to Red (high)
        r = int(255 * attention)
        b = int(255 * (1 - attention))
        g = 0
        return (r, g, b)

    def get_key_frames(
        self,
        input_tensor: torch.Tensor,
        top_k: int = 3,
        threshold: Optional[float] = None
    ) -> List[int]:
        """
        Get indices of key frames based on attention

        Args:
            input_tensor: Input tensor (B, C, T, H, W)
            top_k: Number of top frames to return
            threshold: Minimum attention threshold (optional)

        Returns:
            List of frame indices
        """
        attention = self.extract_temporal_attention(input_tensor)

        if attention is None:
            return []

        # Apply threshold if specified
        if threshold is not None:
            valid_indices = np.where(attention >= threshold)[0]
            attention = attention[valid_indices]
        else:
            valid_indices = np.arange(len(attention))

        # Get top-k
        top_indices = np.argsort(attention)[-top_k:][::-1]

        # Map back to original indices
        key_frames = [int(valid_indices[i]) for i in top_indices]

        return key_frames

    def analyze_attention_distribution(
        self,
        input_tensor: torch.Tensor
    ) -> Dict[str, float]:
        """
        Analyze the distribution of attention weights

        Args:
            input_tensor: Input tensor (B, C, T, H, W)

        Returns:
            Dictionary with distribution statistics
        """
        attention = self.extract_temporal_attention(input_tensor)

        if attention is None:
            return {}

        stats = {
            'mean': float(np.mean(attention)),
            'std': float(np.std(attention)),
            'max': float(np.max(attention)),
            'min': float(np.min(attention)),
            'peak_frame': int(np.argmax(attention)),
            'entropy': float(-np.sum(attention * np.log(attention + 1e-10))),
            'concentration': float(np.max(attention) / np.mean(attention))
        }

        return stats
