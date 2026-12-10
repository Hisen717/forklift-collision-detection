"""
Explainability Visualizer
Creates comprehensive visualizations for model explanations
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from typing import List, Dict, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class ExplainabilityVisualizer:
    """
    Creates comprehensive visualizations combining multiple explainability methods
    """

    def __init__(self, output_size: Tuple[int, int] = (1920, 1080)):
        """
        Initialize visualizer

        Args:
            output_size: Output video/image size (width, height)
        """
        self.output_size = output_size
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def create_comprehensive_visualization(
        self,
        frame: np.ndarray,
        heatmap: np.ndarray,
        prediction: float,
        feature_importances: List[Dict[str, Any]],
        temporal_attention: Optional[np.ndarray] = None,
        explanation_text: Optional[str] = None,
        detected_objects: Optional[List[Dict]] = None
    ) -> np.ndarray:
        """
        Create comprehensive visualization with all explainability components

        Args:
            frame: Original video frame
            heatmap: Attention heatmap
            prediction: Model prediction
            feature_importances: Feature importance scores
            temporal_attention: Temporal attention weights
            explanation_text: Natural language explanation
            detected_objects: Detected objects with bounding boxes

        Returns:
            Visualization as numpy array
        """
        # Create canvas
        canvas = np.zeros((self.output_size[1], self.output_size[0], 3), dtype=np.uint8)

        # Layout: [Main view | Side panel]
        main_width = int(self.output_size[0] * 0.7)
        side_width = self.output_size[0] - main_width

        # === Main View (Left) ===
        main_view = self._create_main_view(
            frame, heatmap, prediction, detected_objects
        )
        main_view = cv2.resize(main_view, (main_width, self.output_size[1]))
        canvas[:, :main_width] = main_view

        # === Side Panel (Right) ===
        side_panel = self._create_side_panel(
            feature_importances,
            temporal_attention,
            explanation_text,
            prediction,
            (side_width, self.output_size[1])
        )
        canvas[:, main_width:] = side_panel

        return canvas

    def _create_main_view(
        self,
        frame: np.ndarray,
        heatmap: np.ndarray,
        prediction: float,
        detected_objects: Optional[List[Dict]] = None
    ) -> np.ndarray:
        """Create main view with frame, heatmap overlay, and detections"""
        # Resize frame
        h, w = frame.shape[:2]
        aspect = w / h

        # Overlay heatmap
        if heatmap is not None:
            heatmap_resized = cv2.resize(heatmap, (w, h))
            if len(heatmap_resized.shape) == 2:
                heatmap_colored = cv2.applyColorMap(
                    (heatmap_resized * 255).astype(np.uint8),
                    cv2.COLORMAP_JET
                )
                heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            else:
                heatmap_colored = heatmap_resized

            # Blend
            alpha = 0.4
            frame = cv2.addWeighted(frame, 1 - alpha, heatmap_colored, alpha, 0)

        # Draw detected objects
        if detected_objects:
            for obj in detected_objects:
                bbox = obj.get('bbox')
                if bbox:
                    x1, y1, x2, y2 = bbox
                    color = (0, 255, 0) if prediction < 0.5 else (255, 0, 0)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

                    label = f"{obj.get('class', 'object')} {obj.get('confidence', 0):.2f}"
                    cv2.putText(frame, label, (int(x1), int(y1) - 10),
                              self.font, 0.5, color, 2)

        # Add prediction indicator
        self._draw_prediction_indicator(frame, prediction)

        return frame

    def _draw_prediction_indicator(self, frame: np.ndarray, prediction: float):
        """Draw prediction indicator on frame"""
        h, w = frame.shape[:2]

        # Draw bar
        bar_height = 30
        bar_y = h - bar_height - 10
        bar_x = 10
        bar_width = 300

        # Background
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                     (50, 50, 50), -1)

        # Prediction bar
        pred_width = int(bar_width * prediction)
        color = self._get_risk_color(prediction)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + pred_width, bar_y + bar_height),
                     color, -1)

        # Text
        text = f"Collision Risk: {prediction*100:.1f}%"
        cv2.putText(frame, text, (bar_x + 5, bar_y + 20),
                   self.font, 0.6, (255, 255, 255), 2)

    def _get_risk_color(self, prediction: float) -> Tuple[int, int, int]:
        """Get color based on risk level"""
        if prediction >= 0.8:
            return (255, 0, 0)  # Red
        elif prediction >= 0.6:
            return (255, 165, 0)  # Orange
        elif prediction >= 0.4:
            return (255, 255, 0)  # Yellow
        else:
            return (0, 255, 0)  # Green

    def _create_side_panel(
        self,
        feature_importances: List[Dict[str, Any]],
        temporal_attention: Optional[np.ndarray],
        explanation_text: Optional[str],
        prediction: float,
        size: Tuple[int, int]
    ) -> np.ndarray:
        """Create side panel with feature importance and explanation"""
        width, height = size
        panel = np.ones((height, width, 3), dtype=np.uint8) * 240

        y_offset = 20

        # Title
        title = "Explainability Analysis"
        cv2.putText(panel, title, (10, y_offset),
                   self.font, 0.7, (0, 0, 0), 2)
        y_offset += 40

        # Feature importance
        y_offset = self._draw_feature_importance(
            panel, feature_importances, y_offset, width
        )

        # Temporal attention
        if temporal_attention is not None:
            y_offset = self._draw_temporal_attention(
                panel, temporal_attention, y_offset, width
            )

        # Explanation text
        if explanation_text:
            y_offset = self._draw_explanation_text(
                panel, explanation_text, y_offset, width
            )

        return panel

    def _draw_feature_importance(
        self,
        panel: np.ndarray,
        feature_importances: List[Dict[str, Any]],
        y_offset: int,
        width: int
    ) -> int:
        """Draw feature importance bars"""
        cv2.putText(panel, "Feature Importance", (10, y_offset),
                   self.font, 0.6, (0, 0, 0), 2)
        y_offset += 30

        # Draw top features
        max_features = min(5, len(feature_importances))
        bar_height = 25
        bar_margin = 5

        for i, feat in enumerate(feature_importances[:max_features]):
            name = feat.get('name', f'Feature {i}')
            importance = feat.get('importance', 0)

            # Truncate name if too long
            if len(name) > 15:
                name = name[:12] + "..."

            # Draw bar background
            cv2.rectangle(panel, (10, y_offset), (width - 10, y_offset + bar_height),
                         (200, 200, 200), -1)

            # Draw importance bar
            bar_width = int((width - 20) * importance)
            color = (100, 150, 255)
            cv2.rectangle(panel, (10, y_offset), (10 + bar_width, y_offset + bar_height),
                         color, -1)

            # Draw text
            text = f"{name}: {importance*100:.1f}%"
            cv2.putText(panel, text, (15, y_offset + 18),
                       self.font, 0.4, (0, 0, 0), 1)

            y_offset += bar_height + bar_margin

        return y_offset + 20

    def _draw_temporal_attention(
        self,
        panel: np.ndarray,
        temporal_attention: np.ndarray,
        y_offset: int,
        width: int
    ) -> int:
        """Draw temporal attention plot"""
        cv2.putText(panel, "Temporal Attention", (10, y_offset),
                   self.font, 0.6, (0, 0, 0), 2)
        y_offset += 30

        # Create mini plot
        plot_height = 100
        plot_width = width - 20

        # Normalize attention
        attention_norm = temporal_attention / (temporal_attention.max() + 1e-8)

        # Draw plot
        points = []
        for i, val in enumerate(attention_norm):
            x = int(10 + (i / len(attention_norm)) * plot_width)
            y = int(y_offset + plot_height - val * plot_height)
            points.append((x, y))

        # Draw line
        for i in range(len(points) - 1):
            cv2.line(panel, points[i], points[i + 1], (255, 100, 100), 2)

        # Draw axes
        cv2.line(panel, (10, y_offset), (10, y_offset + plot_height), (0, 0, 0), 1)
        cv2.line(panel, (10, y_offset + plot_height),
                (10 + plot_width, y_offset + plot_height), (0, 0, 0), 1)

        return y_offset + plot_height + 30

    def _draw_explanation_text(
        self,
        panel: np.ndarray,
        explanation_text: str,
        y_offset: int,
        width: int
    ) -> int:
        """Draw explanation text"""
        cv2.putText(panel, "Explanation", (10, y_offset),
                   self.font, 0.6, (0, 0, 0), 2)
        y_offset += 30

        # Word wrap
        max_chars = 30
        words = explanation_text.split()
        lines = []
        current_line = []

        for word in words:
            current_line.append(word)
            if len(' '.join(current_line)) > max_chars:
                if len(current_line) > 1:
                    current_line.pop()
                    lines.append(' '.join(current_line))
                    current_line = [word]
                else:
                    lines.append(word)
                    current_line = []

        if current_line:
            lines.append(' '.join(current_line))

        # Draw lines
        for line in lines[:10]:  # Max 10 lines
            cv2.putText(panel, line, (10, y_offset),
                       self.font, 0.4, (0, 0, 0), 1)
            y_offset += 20

        return y_offset + 20

    def create_video_with_explanations(
        self,
        video_path: str,
        output_path: str,
        heatmaps: List[np.ndarray],
        predictions: List[float],
        feature_importances_list: List[List[Dict[str, Any]]],
        temporal_attention: Optional[np.ndarray] = None,
        explanations: Optional[List[str]] = None,
        fps: int = 30
    ):
        """
        Create video with explainability overlays

        Args:
            video_path: Input video path
            output_path: Output video path
            heatmaps: List of heatmaps per frame
            predictions: List of predictions per frame
            feature_importances_list: List of feature importances per frame
            temporal_attention: Temporal attention weights
            explanations: List of explanations per frame
            fps: Output video FPS
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, self.output_size)

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Get data for this frame
            heatmap = heatmaps[frame_idx] if frame_idx < len(heatmaps) else None
            prediction = predictions[frame_idx] if frame_idx < len(predictions) else 0.0
            feature_imp = feature_importances_list[frame_idx] if frame_idx < len(feature_importances_list) else []
            explanation = explanations[frame_idx] if explanations and frame_idx < len(explanations) else None

            # Create visualization
            vis_frame = self.create_comprehensive_visualization(
                frame_rgb,
                heatmap,
                prediction,
                feature_imp,
                temporal_attention,
                explanation
            )

            # Convert back to BGR for video writer
            vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
            out.write(vis_frame_bgr)

            frame_idx += 1

            if frame_idx % 30 == 0:
                logger.info(f"Processed {frame_idx}/{total_frames} frames")

        cap.release()
        out.release()

        logger.info(f"Saved explainability video to {output_path}")

    def create_comparison_visualization(
        self,
        frames: List[np.ndarray],
        heatmaps: List[np.ndarray],
        predictions: List[float],
        labels: List[str]
    ) -> np.ndarray:
        """
        Create side-by-side comparison of multiple scenarios

        Args:
            frames: List of frames to compare
            heatmaps: List of heatmaps
            predictions: List of predictions
            labels: List of labels for each scenario

        Returns:
            Comparison visualization
        """
        num_scenarios = len(frames)
        if num_scenarios == 0:
            raise ValueError("No frames provided")

        # Calculate layout
        cols = min(num_scenarios, 3)
        rows = (num_scenarios + cols - 1) // cols

        # Create canvas
        frame_h, frame_w = frames[0].shape[:2]
        canvas_w = frame_w * cols
        canvas_h = frame_h * rows
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        # Place frames
        for idx in range(num_scenarios):
            row = idx // cols
            col = idx % cols

            # Get frame and heatmap
            frame = frames[idx]
            heatmap = heatmaps[idx] if idx < len(heatmaps) else None
            prediction = predictions[idx] if idx < len(predictions) else 0.0
            label = labels[idx] if idx < len(labels) else f"Scenario {idx+1}"

            # Overlay heatmap
            if heatmap is not None:
                heatmap_resized = cv2.resize(heatmap, (frame_w, frame_h))
                if len(heatmap_resized.shape) == 2:
                    heatmap_colored = cv2.applyColorMap(
                        (heatmap_resized * 255).astype(np.uint8),
                        cv2.COLORMAP_JET
                    )
                    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                else:
                    heatmap_colored = heatmap_resized

                frame = cv2.addWeighted(frame, 0.6, heatmap_colored, 0.4, 0)

            # Add label and prediction
            cv2.putText(frame, label, (10, 30),
                       self.font, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, f"Risk: {prediction*100:.1f}%", (10, 70),
                       self.font, 0.8, self._get_risk_color(prediction), 2)

            # Place on canvas
            y_start = row * frame_h
            x_start = col * frame_w
            canvas[y_start:y_start+frame_h, x_start:x_start+frame_w] = frame

        return canvas
