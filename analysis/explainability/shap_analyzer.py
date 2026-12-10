"""
SHAP (SHapley Additive exPlanations) Analyzer
Calculates feature importance for collision detection decisions
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import logging

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not installed. Install with: pip install shap")

logger = logging.getLogger(__name__)


@dataclass
class FeatureImportance:
    """Feature importance result"""
    feature_name: str
    importance: float
    shap_value: float
    base_value: float
    feature_value: Any


class SHAPAnalyzer:
    """
    SHAP-based feature importance analyzer for collision detection
    """

    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str],
        background_data: Optional[np.ndarray] = None,
        num_background_samples: int = 100
    ):
        """
        Initialize SHAP analyzer

        Args:
            model: PyTorch model
            feature_names: List of feature names
            background_data: Background dataset for SHAP (optional)
            num_background_samples: Number of background samples to use
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required. Install with: pip install shap")

        self.model = model
        self.model.eval()
        self.feature_names = feature_names
        self.num_background_samples = num_background_samples

        # Create background dataset
        if background_data is not None:
            if len(background_data) > num_background_samples:
                indices = np.random.choice(
                    len(background_data),
                    num_background_samples,
                    replace=False
                )
                self.background_data = background_data[indices]
            else:
                self.background_data = background_data
        else:
            self.background_data = None

        # Initialize explainer (will be created when needed)
        self.explainer = None

    def _create_explainer(self, data_type: str = "tabular"):
        """Create SHAP explainer based on data type"""
        if data_type == "tabular":
            # For tabular/sensor data
            def model_predict(x):
                with torch.no_grad():
                    x_tensor = torch.FloatTensor(x)
                    if torch.cuda.is_available():
                        x_tensor = x_tensor.cuda()
                    output = self.model(x_tensor)
                    return output.cpu().numpy()

            if self.background_data is not None:
                self.explainer = shap.KernelExplainer(
                    model_predict,
                    self.background_data
                )
            else:
                # Use a simple explainer without background
                self.explainer = shap.Explainer(model_predict)

        elif data_type == "deep":
            # For deep learning models
            if self.background_data is not None:
                background_tensor = torch.FloatTensor(self.background_data)
                if torch.cuda.is_available():
                    background_tensor = background_tensor.cuda()
                self.explainer = shap.DeepExplainer(self.model, background_tensor)
            else:
                raise ValueError("Background data required for DeepExplainer")

    def analyze_features(
        self,
        input_data: np.ndarray,
        feature_values: Optional[Dict[str, Any]] = None,
        data_type: str = "tabular"
    ) -> List[FeatureImportance]:
        """
        Analyze feature importance using SHAP

        Args:
            input_data: Input data to explain (N, features)
            feature_values: Dictionary mapping feature names to values
            data_type: Type of data ("tabular" or "deep")

        Returns:
            List of FeatureImportance objects
        """
        if self.explainer is None:
            self._create_explainer(data_type)

        # Calculate SHAP values
        if data_type == "tabular":
            shap_values = self.explainer.shap_values(input_data)
            base_value = self.explainer.expected_value
        else:
            input_tensor = torch.FloatTensor(input_data)
            if torch.cuda.is_available():
                input_tensor = input_tensor.cuda()
            shap_values = self.explainer.shap_values(input_tensor)
            base_value = 0.0

        # Handle multi-class output
        if isinstance(shap_values, list):
            # Use the positive class (collision)
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1] if len(base_value) > 1 else base_value[0]

        # Create FeatureImportance objects
        feature_importances = []

        for i, feature_name in enumerate(self.feature_names):
            if i >= shap_values.shape[-1]:
                break

            shap_val = float(shap_values[0, i]) if len(shap_values.shape) > 1 else float(shap_values[i])
            importance = abs(shap_val)

            # Get feature value
            if feature_values and feature_name in feature_values:
                feat_value = feature_values[feature_name]
            else:
                feat_value = float(input_data[0, i]) if len(input_data.shape) > 1 else float(input_data[i])

            feature_importances.append(FeatureImportance(
                feature_name=feature_name,
                importance=importance,
                shap_value=shap_val,
                base_value=float(base_value),
                feature_value=feat_value
            ))

        # Sort by importance
        feature_importances.sort(key=lambda x: x.importance, reverse=True)

        return feature_importances

    def get_top_features(
        self,
        input_data: np.ndarray,
        top_k: int = 5,
        feature_values: Optional[Dict[str, Any]] = None
    ) -> List[FeatureImportance]:
        """
        Get top-k most important features

        Args:
            input_data: Input data to explain
            top_k: Number of top features to return
            feature_values: Dictionary mapping feature names to values

        Returns:
            List of top-k FeatureImportance objects
        """
        all_features = self.analyze_features(input_data, feature_values)
        return all_features[:top_k]

    def explain_prediction(
        self,
        input_data: np.ndarray,
        feature_values: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive explanation for a prediction

        Args:
            input_data: Input data to explain
            feature_values: Dictionary mapping feature names to values

        Returns:
            Dictionary with explanation details
        """
        feature_importances = self.analyze_features(input_data, feature_values)

        # Get model prediction
        with torch.no_grad():
            input_tensor = torch.FloatTensor(input_data)
            if torch.cuda.is_available():
                input_tensor = input_tensor.cuda()
            output = self.model(input_tensor)
            prediction = torch.sigmoid(output).cpu().numpy()[0]

        # Calculate contribution percentages
        total_importance = sum(f.importance for f in feature_importances)
        if total_importance > 0:
            for feat in feature_importances:
                feat.contribution_pct = (feat.importance / total_importance) * 100
        else:
            for feat in feature_importances:
                feat.contribution_pct = 0.0

        # Separate positive and negative contributions
        positive_features = [f for f in feature_importances if f.shap_value > 0]
        negative_features = [f for f in feature_importances if f.shap_value < 0]

        explanation = {
            'prediction': float(prediction),
            'base_value': feature_importances[0].base_value if feature_importances else 0.0,
            'all_features': feature_importances,
            'top_positive_features': positive_features[:5],
            'top_negative_features': negative_features[:5],
            'num_features': len(feature_importances)
        }

        return explanation


class MultiModalSHAPAnalyzer:
    """
    SHAP analyzer for multimodal models (video + sensor)
    """

    def __init__(
        self,
        model: nn.Module,
        video_feature_names: List[str],
        sensor_feature_names: List[str],
        background_video: Optional[np.ndarray] = None,
        background_sensor: Optional[np.ndarray] = None
    ):
        """
        Initialize multimodal SHAP analyzer

        Args:
            model: Multimodal model
            video_feature_names: Video feature names
            sensor_feature_names: Sensor feature names
            background_video: Background video data
            background_sensor: Background sensor data
        """
        self.model = model
        self.video_feature_names = video_feature_names
        self.sensor_feature_names = sensor_feature_names
        self.background_video = background_video
        self.background_sensor = background_sensor

    def analyze_modality_importance(
        self,
        video_input: torch.Tensor,
        sensor_input: torch.Tensor
    ) -> Dict[str, float]:
        """
        Analyze the importance of each modality

        Args:
            video_input: Video input tensor
            sensor_input: Sensor input tensor

        Returns:
            Dictionary with modality importance scores
        """
        self.model.eval()

        # Get baseline prediction
        with torch.no_grad():
            baseline_output = self.model(video_input, sensor_input)
            baseline_pred = torch.sigmoid(baseline_output).item()

        # Video-only prediction
        with torch.no_grad():
            zero_sensor = torch.zeros_like(sensor_input)
            video_only_output = self.model(video_input, zero_sensor)
            video_only_pred = torch.sigmoid(video_only_output).item()

        # Sensor-only prediction
        with torch.no_grad():
            zero_video = torch.zeros_like(video_input)
            sensor_only_output = self.model(zero_video, sensor_input)
            sensor_only_pred = torch.sigmoid(sensor_only_output).item()

        # Calculate importance
        video_importance = abs(baseline_pred - sensor_only_pred)
        sensor_importance = abs(baseline_pred - video_only_pred)

        total = video_importance + sensor_importance
        if total > 0:
            video_importance /= total
            sensor_importance /= total

        return {
            'video': video_importance,
            'sensor': sensor_importance,
            'baseline_prediction': baseline_pred,
            'video_only_prediction': video_only_pred,
            'sensor_only_prediction': sensor_only_pred
        }

    def analyze_sensor_features(
        self,
        video_input: torch.Tensor,
        sensor_input: np.ndarray,
        feature_values: Optional[Dict[str, Any]] = None
    ) -> List[FeatureImportance]:
        """
        Analyze sensor feature importance

        Args:
            video_input: Video input tensor (kept constant)
            sensor_input: Sensor input array
            feature_values: Dictionary mapping feature names to values

        Returns:
            List of FeatureImportance objects for sensor features
        """
        # Create a wrapper function for SHAP
        def model_predict_sensor(sensor_data):
            with torch.no_grad():
                sensor_tensor = torch.FloatTensor(sensor_data)
                if torch.cuda.is_available():
                    sensor_tensor = sensor_tensor.cuda()
                    video_input_cuda = video_input.cuda()
                else:
                    video_input_cuda = video_input

                output = self.model(video_input_cuda, sensor_tensor)
                return torch.sigmoid(output).cpu().numpy()

        # Create SHAP explainer
        if self.background_sensor is not None:
            explainer = shap.KernelExplainer(
                model_predict_sensor,
                self.background_sensor[:100]
            )
        else:
            explainer = shap.Explainer(model_predict_sensor)

        # Calculate SHAP values
        shap_values = explainer.shap_values(sensor_input)
        base_value = explainer.expected_value

        # Handle multi-class
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1] if len(base_value) > 1 else base_value[0]

        # Create FeatureImportance objects
        feature_importances = []
        for i, feature_name in enumerate(self.sensor_feature_names):
            if i >= shap_values.shape[-1]:
                break

            shap_val = float(shap_values[0, i]) if len(shap_values.shape) > 1 else float(shap_values[i])
            importance = abs(shap_val)

            feat_value = feature_values.get(feature_name) if feature_values else float(sensor_input[0, i])

            feature_importances.append(FeatureImportance(
                feature_name=feature_name,
                importance=importance,
                shap_value=shap_val,
                base_value=float(base_value),
                feature_value=feat_value
            ))

        feature_importances.sort(key=lambda x: x.importance, reverse=True)
        return feature_importances
