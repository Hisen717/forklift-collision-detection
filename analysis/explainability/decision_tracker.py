"""
Decision Path Tracker
Tracks and visualizes the decision-making process of the model
"""

import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
import logging

logger = logging.getLogger(__name__)


class DecisionType(Enum):
    """Type of decision node"""
    INPUT = "input"
    FEATURE_EXTRACTION = "feature_extraction"
    ATTENTION = "attention"
    FUSION = "fusion"
    CLASSIFICATION = "classification"
    OUTPUT = "output"


@dataclass
class DecisionNode:
    """Node in the decision path"""
    node_id: str
    node_type: DecisionType
    layer_name: str
    timestamp: float

    # Input/Output
    input_shape: Optional[Tuple] = None
    output_shape: Optional[Tuple] = None

    # Activation statistics
    activation_mean: Optional[float] = None
    activation_std: Optional[float] = None
    activation_max: Optional[float] = None
    activation_min: Optional[float] = None

    # Feature importance
    feature_importance: Optional[Dict[str, float]] = None

    # Attention weights
    attention_weights: Optional[np.ndarray] = None

    # Decision confidence
    confidence: Optional[float] = None

    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Child nodes
    children: List[str] = field(default_factory=list)


class DecisionPathTracker:
    """
    Tracks the decision-making process through the model
    Records activations, attention, and intermediate decisions
    """

    def __init__(self, model, track_layers: Optional[List[str]] = None):
        """
        Initialize decision path tracker

        Args:
            model: PyTorch model
            track_layers: List of layer names to track (if None, tracks all)
        """
        self.model = model
        self.track_layers = track_layers

        # Decision path storage
        self.decision_nodes: Dict[str, DecisionNode] = {}
        self.execution_order: List[str] = []
        self.current_timestamp = 0.0

        # Hook handles
        self.hook_handles = []

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register forward hooks on model layers"""
        for name, module in self.model.named_modules():
            # Skip if not in track list
            if self.track_layers is not None and name not in self.track_layers:
                continue

            # Skip container modules
            if len(list(module.children())) > 0:
                continue

            # Register hook
            handle = module.register_forward_hook(
                self._create_hook(name, module)
            )
            self.hook_handles.append(handle)

    def _create_hook(self, layer_name: str, module):
        """Create a forward hook for a layer"""
        def hook(module, input, output):
            # Create node ID
            node_id = f"{layer_name}_{self.current_timestamp}"

            # Determine node type
            node_type = self._infer_node_type(layer_name, module)

            # Extract activation statistics
            if hasattr(output, 'detach'):
                output_tensor = output.detach()
                activation_stats = {
                    'mean': float(output_tensor.mean()),
                    'std': float(output_tensor.std()),
                    'max': float(output_tensor.max()),
                    'min': float(output_tensor.min())
                }
                output_shape = tuple(output_tensor.shape)
            else:
                activation_stats = {}
                output_shape = None

            # Get input shape
            if isinstance(input, tuple) and len(input) > 0:
                if hasattr(input[0], 'shape'):
                    input_shape = tuple(input[0].shape)
                else:
                    input_shape = None
            else:
                input_shape = None

            # Create decision node
            node = DecisionNode(
                node_id=node_id,
                node_type=node_type,
                layer_name=layer_name,
                timestamp=self.current_timestamp,
                input_shape=input_shape,
                output_shape=output_shape,
                activation_mean=activation_stats.get('mean'),
                activation_std=activation_stats.get('std'),
                activation_max=activation_stats.get('max'),
                activation_min=activation_stats.get('min')
            )

            # Store node
            self.decision_nodes[node_id] = node
            self.execution_order.append(node_id)

            self.current_timestamp += 0.001

        return hook

    def _infer_node_type(self, layer_name: str, module) -> DecisionType:
        """Infer the type of decision node from layer name and module"""
        layer_lower = layer_name.lower()

        if 'attention' in layer_lower or 'attn' in layer_lower:
            return DecisionType.ATTENTION
        elif 'fusion' in layer_lower or 'concat' in layer_lower or 'merge' in layer_lower:
            return DecisionType.FUSION
        elif 'fc' in layer_lower or 'classifier' in layer_lower or 'head' in layer_lower:
            return DecisionType.CLASSIFICATION
        elif 'conv' in layer_lower or 'pool' in layer_lower or 'bn' in layer_lower:
            return DecisionType.FEATURE_EXTRACTION
        else:
            return DecisionType.FEATURE_EXTRACTION

    def track_inference(self, input_data, target_class: Optional[int] = None):
        """
        Track a single inference pass

        Args:
            input_data: Input to the model
            target_class: Target class for analysis

        Returns:
            Model output
        """
        # Reset tracking
        self.reset()

        # Add input node
        input_node = DecisionNode(
            node_id="input_0",
            node_type=DecisionType.INPUT,
            layer_name="input",
            timestamp=0.0,
            output_shape=tuple(input_data.shape) if hasattr(input_data, 'shape') else None
        )
        self.decision_nodes["input_0"] = input_node
        self.execution_order.append("input_0")

        self.current_timestamp = 0.001

        # Forward pass
        output = self.model(input_data)

        # Add output node
        output_node = DecisionNode(
            node_id="output_final",
            node_type=DecisionType.OUTPUT,
            layer_name="output",
            timestamp=self.current_timestamp,
            input_shape=tuple(output.shape),
            confidence=float(output.max()) if hasattr(output, 'max') else None
        )
        self.decision_nodes["output_final"] = output_node
        self.execution_order.append("output_final")

        return output

    def get_decision_path(self) -> List[DecisionNode]:
        """Get the complete decision path in execution order"""
        return [self.decision_nodes[node_id] for node_id in self.execution_order]

    def get_critical_nodes(self, top_k: int = 5) -> List[DecisionNode]:
        """
        Get the most critical nodes based on activation magnitude

        Args:
            top_k: Number of top nodes to return

        Returns:
            List of critical decision nodes
        """
        # Filter nodes with activation statistics
        nodes_with_stats = [
            node for node in self.decision_nodes.values()
            if node.activation_max is not None
        ]

        # Sort by activation magnitude
        nodes_with_stats.sort(key=lambda x: abs(x.activation_max), reverse=True)

        return nodes_with_stats[:top_k]

    def get_nodes_by_type(self, node_type: DecisionType) -> List[DecisionNode]:
        """Get all nodes of a specific type"""
        return [
            node for node in self.decision_nodes.values()
            if node.node_type == node_type
        ]

    def summarize_path(self) -> Dict[str, Any]:
        """
        Generate a summary of the decision path

        Returns:
            Dictionary with path summary
        """
        path = self.get_decision_path()

        # Count nodes by type
        type_counts = {}
        for node in path:
            type_name = node.node_type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1

        # Get critical nodes
        critical_nodes = self.get_critical_nodes(top_k=5)

        # Calculate path statistics
        activations = [
            node.activation_mean for node in path
            if node.activation_mean is not None
        ]

        summary = {
            'total_nodes': len(path),
            'node_type_counts': type_counts,
            'critical_nodes': [
                {
                    'layer': node.layer_name,
                    'type': node.node_type.value,
                    'activation_max': node.activation_max
                }
                for node in critical_nodes
            ],
            'avg_activation': float(np.mean(activations)) if activations else 0.0,
            'max_activation': float(np.max(activations)) if activations else 0.0,
            'execution_time': self.current_timestamp
        }

        return summary

    def export_to_json(self, filepath: str):
        """Export decision path to JSON file"""
        path = self.get_decision_path()

        # Convert to serializable format
        path_data = []
        for node in path:
            node_data = {
                'node_id': node.node_id,
                'node_type': node.node_type.value,
                'layer_name': node.layer_name,
                'timestamp': node.timestamp,
                'input_shape': node.input_shape,
                'output_shape': node.output_shape,
                'activation_mean': node.activation_mean,
                'activation_std': node.activation_std,
                'activation_max': node.activation_max,
                'activation_min': node.activation_min,
                'confidence': node.confidence,
                'metadata': node.metadata
            }
            path_data.append(node_data)

        with open(filepath, 'w') as f:
            json.dump({
                'decision_path': path_data,
                'summary': self.summarize_path()
            }, f, indent=2)

    def visualize_path(self, save_path: Optional[str] = None):
        """
        Visualize the decision path as a flowchart

        Args:
            save_path: Path to save visualization
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
            from matplotlib.patches import FancyBboxPatch
        except ImportError:
            logger.error("Matplotlib required for visualization")
            return

        path = self.get_decision_path()

        # Create figure
        fig, ax = plt.subplots(figsize=(12, len(path) * 0.5))

        # Color map for node types
        color_map = {
            DecisionType.INPUT: '#A8DADC',
            DecisionType.FEATURE_EXTRACTION: '#457B9D',
            DecisionType.ATTENTION: '#E63946',
            DecisionType.FUSION: '#F1FAEE',
            DecisionType.CLASSIFICATION: '#2A9D8F',
            DecisionType.OUTPUT: '#264653'
        }

        # Draw nodes
        y_pos = len(path) - 1
        for node in path:
            color = color_map.get(node.node_type, '#CCCCCC')

            # Draw box
            box = FancyBboxPatch(
                (0.1, y_pos - 0.3),
                0.8, 0.6,
                boxstyle="round,pad=0.05",
                facecolor=color,
                edgecolor='black',
                linewidth=1.5
            )
            ax.add_patch(box)

            # Add text
            label = f"{node.layer_name}\n{node.node_type.value}"
            if node.activation_max is not None:
                label += f"\nmax: {node.activation_max:.3f}"

            ax.text(0.5, y_pos, label, ha='center', va='center', fontsize=8)

            # Draw arrow to next node
            if y_pos > 0:
                ax.arrow(0.5, y_pos - 0.3, 0, -0.3,
                        head_width=0.05, head_length=0.05,
                        fc='gray', ec='gray')

            y_pos -= 1

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, len(path) - 0.5)
        ax.axis('off')
        ax.set_title('Decision Path Visualization', fontsize=14, fontweight='bold')

        # Add legend
        legend_elements = [
            mpatches.Patch(color=color, label=dtype.value)
            for dtype, color in color_map.items()
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig

    def reset(self):
        """Reset tracking state"""
        self.decision_nodes.clear()
        self.execution_order.clear()
        self.current_timestamp = 0.0

    def cleanup(self):
        """Remove all hooks"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()

    def __del__(self):
        """Cleanup on deletion"""
        self.cleanup()
