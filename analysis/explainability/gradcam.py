"""
Grad-CAM++ Implementation for Visual Attention Heatmaps
Generates class activation maps to visualize what the model focuses on
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Optional, Tuple, List, Dict
import logging

logger = logging.getLogger(__name__)


class GradCAMPlusPlus:
    """
    Grad-CAM++ implementation for generating visual attention heatmaps
    Improved version of Grad-CAM with better localization
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        """
        Initialize Grad-CAM++

        Args:
            model: PyTorch model
            target_layer: Target layer for activation extraction (usually last conv layer)
        """
        self.model = model
        self.model.eval()

        # Find target layer if not specified
        if target_layer is None:
            target_layer = self._find_target_layer()

        self.target_layer = target_layer

        # Storage for activations and gradients
        self.activations = None
        self.gradients = None

        # Register hooks
        self._register_hooks()

    def _find_target_layer(self) -> nn.Module:
        """Find the last convolutional layer in the model"""
        target_layer = None
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                target_layer = module

        if target_layer is None:
            raise ValueError("No convolutional layer found in model")

        return target_layer

    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Generate Grad-CAM++ heatmap

        Args:
            input_tensor: Input tensor (B, C, H, W) or (B, C, T, H, W)
            target_class: Target class index (if None, uses predicted class)
            normalize: Whether to normalize heatmap to [0, 1]

        Returns:
            Heatmap as numpy array (H, W)
        """
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)

        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # Get activations and gradients
        activations = self.activations  # (B, C, H, W) or (B, C, T, H, W)
        gradients = self.gradients

        # Handle 3D convolutions (temporal)
        if len(activations.shape) == 5:
            # Average over temporal dimension
            activations = activations.mean(dim=2)
            gradients = gradients.mean(dim=2)

        # Calculate Grad-CAM++ weights
        alpha_num = gradients.pow(2)
        alpha_denom = 2 * gradients.pow(2) + \
                      (activations * gradients.pow(3)).sum(dim=(2, 3), keepdim=True)
        alpha_denom = torch.where(
            alpha_denom != 0.0,
            alpha_denom,
            torch.ones_like(alpha_denom)
        )

        alphas = alpha_num / alpha_denom

        # Calculate weights
        weights = (alphas * F.relu(gradients)).sum(dim=(2, 3))

        # Generate heatmap
        heatmap = (weights.unsqueeze(-1).unsqueeze(-1) * activations).sum(dim=1)
        heatmap = F.relu(heatmap)

        # Convert to numpy
        heatmap = heatmap.squeeze().cpu().numpy()

        # Normalize
        if normalize and heatmap.max() > 0:
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

        return heatmap

    def generate_temporal_heatmaps(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> List[np.ndarray]:
        """
        Generate heatmaps for each temporal frame

        Args:
            input_tensor: Input tensor (B, C, T, H, W)
            target_class: Target class index

        Returns:
            List of heatmaps, one per frame
        """
        if len(input_tensor.shape) != 5:
            raise ValueError("Input must be 5D tensor (B, C, T, H, W)")

        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)

        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # Get activations and gradients
        activations = self.activations  # (B, C, T, H, W)
        gradients = self.gradients

        num_frames = activations.shape[2]
        heatmaps = []

        for t in range(num_frames):
            # Extract frame
            frame_activations = activations[:, :, t, :, :]
            frame_gradients = gradients[:, :, t, :, :]

            # Calculate Grad-CAM++ weights
            alpha_num = frame_gradients.pow(2)
            alpha_denom = 2 * frame_gradients.pow(2) + \
                          (frame_activations * frame_gradients.pow(3)).sum(dim=(2, 3), keepdim=True)
            alpha_denom = torch.where(
                alpha_denom != 0.0,
                alpha_denom,
                torch.ones_like(alpha_denom)
            )

            alphas = alpha_num / alpha_denom
            weights = (alphas * F.relu(frame_gradients)).sum(dim=(2, 3))

            # Generate heatmap
            heatmap = (weights.unsqueeze(-1).unsqueeze(-1) * frame_activations).sum(dim=1)
            heatmap = F.relu(heatmap)
            heatmap = heatmap.squeeze().cpu().numpy()

            # Normalize
            if heatmap.max() > 0:
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

            heatmaps.append(heatmap)

        return heatmaps


def generate_attention_heatmap(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: Optional[nn.Module] = None,
    target_class: Optional[int] = None,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Generate and visualize attention heatmap

    Args:
        model: PyTorch model
        input_tensor: Input tensor
        target_layer: Target layer for Grad-CAM
        target_class: Target class index
        colormap: OpenCV colormap

    Returns:
        Colored heatmap as numpy array (H, W, 3)
    """
    gradcam = GradCAMPlusPlus(model, target_layer)
    heatmap = gradcam.generate_heatmap(input_tensor, target_class)

    # Resize to input size
    if len(input_tensor.shape) == 4:
        target_size = (input_tensor.shape[3], input_tensor.shape[2])
    else:  # 5D
        target_size = (input_tensor.shape[4], input_tensor.shape[3])

    heatmap = cv2.resize(heatmap, target_size)

    # Apply colormap
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    return colored_heatmap


def overlay_heatmap_on_image(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Overlay heatmap on original image

    Args:
        image: Original image (H, W, 3)
        heatmap: Colored heatmap (H, W, 3)
        alpha: Blending factor

    Returns:
        Overlayed image
    """
    # Ensure same size
    if image.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

    # Ensure uint8
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    # Blend
    overlayed = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)

    return overlayed


class MultiModalGradCAM:
    """
    Grad-CAM for multimodal models (video + sensor data)
    """

    def __init__(
        self,
        model: nn.Module,
        video_layer: Optional[nn.Module] = None,
        sensor_layer: Optional[nn.Module] = None
    ):
        """
        Initialize multimodal Grad-CAM

        Args:
            model: Multimodal model
            video_layer: Target layer for video branch
            sensor_layer: Target layer for sensor branch
        """
        self.model = model
        self.video_gradcam = GradCAMPlusPlus(model, video_layer) if video_layer else None
        self.sensor_layer = sensor_layer

        self.sensor_activations = None
        self.sensor_gradients = None

        if sensor_layer:
            self._register_sensor_hooks()

    def _register_sensor_hooks(self):
        """Register hooks for sensor branch"""
        def forward_hook(module, input, output):
            self.sensor_activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.sensor_gradients = grad_output[0].detach()

        self.sensor_layer.register_forward_hook(forward_hook)
        self.sensor_layer.register_full_backward_hook(backward_hook)

    def generate_multimodal_heatmaps(
        self,
        video_input: torch.Tensor,
        sensor_input: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """
        Generate heatmaps for both modalities

        Args:
            video_input: Video input tensor
            sensor_input: Sensor input tensor
            target_class: Target class index

        Returns:
            Dictionary with 'video' and 'sensor' heatmaps
        """
        self.model.zero_grad()

        # Forward pass
        output = self.model(video_input, sensor_input)

        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        heatmaps = {}

        # Video heatmap
        if self.video_gradcam:
            video_heatmap = self.video_gradcam.generate_heatmap(
                video_input,
                target_class,
                normalize=True
            )
            heatmaps['video'] = video_heatmap

        # Sensor importance (feature-level)
        if self.sensor_activations is not None and self.sensor_gradients is not None:
            sensor_importance = (self.sensor_activations * self.sensor_gradients).mean(dim=0)
            sensor_importance = sensor_importance.cpu().numpy()
            sensor_importance = np.abs(sensor_importance)

            # Normalize
            if sensor_importance.max() > 0:
                sensor_importance = sensor_importance / sensor_importance.max()

            heatmaps['sensor'] = sensor_importance

        return heatmaps
