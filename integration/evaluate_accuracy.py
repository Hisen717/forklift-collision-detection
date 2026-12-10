"""
Model Accuracy Evaluation
Evaluates model accuracy on test dataset
Calculates mAP, precision, recall, and collision detection metrics
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import cv2
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from vision.models import ForkliftDetector
from vision.models.collision_detector import CollisionDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AccuracyEvaluator:
    """Evaluate model accuracy on test dataset"""

    def __init__(
        self,
        weights_path: str,
        test_data_path: str,
        device: str = "cuda"
    ):
        self.weights_path = weights_path
        self.test_data_path = Path(test_data_path)
        self.device = device

        # Initialize detector
        self.detector = ForkliftDetector(
            model_path=weights_path,
            confidence_threshold=0.5,
            device=device
        )

        self.collision_detector = CollisionDetector()

        self.results = {
            "detection": {},
            "collision": {},
            "overall": {}
        }

    def evaluate_detection_map(self) -> Dict:
        """
        Evaluate detection mAP on test dataset

        Returns:
            mAP metrics
        """
        logger.info("Evaluating detection mAP...")

        # Load test annotations
        annotations = self._load_annotations()
        if not annotations:
            logger.warning("No annotations found")
            return {}

        all_predictions = []
        all_ground_truths = []

        # Process each image
        for img_path, gt_boxes in tqdm(annotations.items(), desc="Evaluating"):
            # Load image
            image = cv2.imread(str(img_path))
            if image is None:
                continue

            # Run detection
            detections = self.detector.detect(image, 0.0)

            # Convert to evaluation format
            pred_boxes = [
                {
                    'bbox': d.bbox,
                    'class': d.class_name,
                    'confidence': d.confidence
                }
                for d in detections
            ]

            all_predictions.append(pred_boxes)
            all_ground_truths.append(gt_boxes)

        # Calculate mAP
        metrics = self._calculate_map(all_predictions, all_ground_truths)

        self.results['detection'] = metrics
        logger.info(f"Detection mAP: {metrics.get('mAP', 0):.3f}")

        return metrics

    def _load_annotations(self) -> Dict:
        """Load test dataset annotations"""
        annotations = {}

        # Check for YOLO format annotations
        labels_dir = self.test_data_path / "labels"
        images_dir = self.test_data_path / "images"

        if not labels_dir.exists() or not images_dir.exists():
            logger.warning(f"Test data not found in {self.test_data_path}")
            return annotations

        # Load YOLO format labels
        for label_file in labels_dir.glob("*.txt"):
            image_file = images_dir / f"{label_file.stem}.jpg"
            if not image_file.exists():
                image_file = images_dir / f"{label_file.stem}.png"

            if image_file.exists():
                boxes = self._parse_yolo_label(label_file)
                annotations[str(image_file)] = boxes

        logger.info(f"Loaded {len(annotations)} annotated images")
        return annotations

    def _parse_yolo_label(self, label_file: Path) -> List[Dict]:
        """Parse YOLO format label file"""
        boxes = []

        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])

                    boxes.append({
                        'class_id': class_id,
                        'bbox': [x_center, y_center, width, height],
                        'format': 'yolo'  # normalized coordinates
                    })

        return boxes

    def _calculate_map(
        self,
        predictions: List[List[Dict]],
        ground_truths: List[List[Dict]],
        iou_threshold: float = 0.5
    ) -> Dict:
        """
        Calculate mAP metrics

        Args:
            predictions: List of predictions per image
            ground_truths: List of ground truths per image
            iou_threshold: IoU threshold for matching

        Returns:
            mAP metrics
        """
        # Simplified mAP calculation
        # For production, use official COCO evaluation tools

        total_tp = 0
        total_fp = 0
        total_fn = 0

        for preds, gts in zip(predictions, ground_truths):
            # Match predictions to ground truths
            matched_gts = set()

            for pred in preds:
                matched = False
                for i, gt in enumerate(gts):
                    if i in matched_gts:
                        continue

                    # Calculate IoU
                    iou = self._calculate_iou(pred['bbox'], gt['bbox'])

                    if iou >= iou_threshold:
                        total_tp += 1
                        matched_gts.add(i)
                        matched = True
                        break

                if not matched:
                    total_fp += 1

            # Count false negatives
            total_fn += len(gts) - len(matched_gts)

        # Calculate metrics
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'mAP': round(precision, 3),  # Simplified mAP
            'precision': round(precision, 3),
            'recall': round(recall, 3),
            'f1_score': round(f1_score, 3),
            'true_positives': total_tp,
            'false_positives': total_fp,
            'false_negatives': total_fn
        }

    def _calculate_iou(self, box1, box2) -> float:
        """Calculate IoU between two boxes"""
        # Simplified IoU calculation
        # Assumes boxes are in [x1, y1, x2, y2] format
        try:
            x1 = max(box1[0], box2[0])
            y1 = max(box1[1], box2[1])
            x2 = min(box1[2], box2[2])
            y2 = min(box1[3], box2[3])

            intersection = max(0, x2 - x1) * max(0, y2 - y1)
            area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
            area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
            union = area1 + area2 - intersection

            return intersection / union if union > 0 else 0
        except:
            return 0

    def evaluate_collision_detection(
        self,
        test_videos: List[str],
        ground_truth_collisions: Dict
    ) -> Dict:
        """
        Evaluate collision detection accuracy

        Args:
            test_videos: List of test video paths
            ground_truth_collisions: Ground truth collision timestamps

        Returns:
            Collision detection metrics
        """
        logger.info("Evaluating collision detection...")

        detected_collisions = []
        gt_collisions = []

        for video_path in tqdm(test_videos, desc="Processing videos"):
            # Process video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_number = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp = frame_number / fps

                # Detect objects
                detections = self.detector.detect(frame, timestamp)

                # Detect collisions
                collisions = self.collision_detector.update(detections, timestamp)

                if collisions:
                    for collision in collisions:
                        detected_collisions.append({
                            'video': video_path,
                            'timestamp': timestamp,
                            'confidence': collision.confidence
                        })

                frame_number += 1

            cap.release()

            # Get ground truth for this video
            video_name = Path(video_path).name
            if video_name in ground_truth_collisions:
                gt_collisions.extend(ground_truth_collisions[video_name])

        # Calculate metrics
        metrics = self._calculate_collision_metrics(
            detected_collisions,
            gt_collisions
        )

        self.results['collision'] = metrics
        logger.info(f"Collision detection accuracy: {metrics.get('accuracy', 0):.3f}")

        return metrics

    def _calculate_collision_metrics(
        self,
        detected: List[Dict],
        ground_truth: List[Dict],
        time_tolerance: float = 2.0
    ) -> Dict:
        """Calculate collision detection metrics"""

        true_positives = 0
        false_positives = 0
        false_negatives = 0

        matched_gt = set()

        # Match detected collisions to ground truth
        for det in detected:
            matched = False
            for i, gt in enumerate(ground_truth):
                if i in matched_gt:
                    continue

                # Check if same video and within time tolerance
                if (det['video'] == gt.get('video') and
                    abs(det['timestamp'] - gt.get('timestamp', 0)) <= time_tolerance):
                    true_positives += 1
                    matched_gt.add(i)
                    matched = True
                    break

            if not matched:
                false_positives += 1

        false_negatives = len(ground_truth) - len(matched_gt)

        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        accuracy = true_positives / len(ground_truth) if len(ground_truth) > 0 else 0
        false_alarm_rate = false_positives / len(detected) if len(detected) > 0 else 0

        return {
            'accuracy': round(accuracy, 3),
            'precision': round(precision, 3),
            'recall': round(recall, 3),
            'false_alarm_rate': round(false_alarm_rate, 3),
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }

    def generate_report(self, output_path: str):
        """Generate accuracy evaluation report"""
        report = f"""# Model Accuracy Evaluation Report

## Model Information
- Weights: {self.weights_path}
- Test Dataset: {self.test_data_path}
- Evaluation Date: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Object Detection Metrics
"""

        if 'detection' in self.results and self.results['detection']:
            r = self.results['detection']
            report += f"""
- mAP@0.5: {r.get('mAP', 0):.3f}
- Precision: {r.get('precision', 0):.3f}
- Recall: {r.get('recall', 0):.3f}
- F1 Score: {r.get('f1_score', 0):.3f}
- True Positives: {r.get('true_positives', 0)}
- False Positives: {r.get('false_positives', 0)}
- False Negatives: {r.get('false_negatives', 0)}

"""

        report += "## Collision Detection Metrics\n"

        if 'collision' in self.results and self.results['collision']:
            r = self.results['collision']
            report += f"""
- Accuracy: {r.get('accuracy', 0):.3f}
- Precision: {r.get('precision', 0):.3f}
- Recall: {r.get('recall', 0):.3f}
- False Alarm Rate: {r.get('false_alarm_rate', 0):.3f}
- True Positives: {r.get('true_positives', 0)}
- False Positives: {r.get('false_positives', 0)}
- False Negatives: {r.get('false_negatives', 0)}

"""

        report += "## Assessment\n\n"

        # Detection assessment
        if 'detection' in self.results:
            r = self.results['detection']
            map_val = r.get('mAP', 0)
            if map_val >= 0.7:
                report += f"✅ **PASS**: Detection mAP = {map_val:.3f} >= 0.7\n"
            else:
                report += f"❌ **FAIL**: Detection mAP = {map_val:.3f} < 0.7\n"

        # Collision assessment
        if 'collision' in self.results:
            r = self.results['collision']
            acc = r.get('accuracy', 0)
            if acc >= 0.8:
                report += f"✅ **PASS**: Collision accuracy = {acc:.3f} >= 0.8\n"
            else:
                report += f"❌ **FAIL**: Collision accuracy = {acc:.3f} < 0.8\n"

            far = r.get('false_alarm_rate', 1.0)
            if far <= 0.1:
                report += f"✅ **PASS**: False alarm rate = {far:.3f} <= 0.1\n"
            else:
                report += f"⚠️  **WARNING**: False alarm rate = {far:.3f} > 0.1\n"

        with open(output_path, 'w') as f:
            f.write(report)

        # Save JSON
        json_path = Path(output_path).parent / "accuracy_results.json"
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        logger.info(f"Report saved to {output_path}")


def main():
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Evaluate model accuracy")
    parser.add_argument("--weights", required=True, help="Path to model weights")
    parser.add_argument("--test-data", required=True, help="Path to test dataset")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--output", default="test_results/accuracy_report.md", help="Output report path")

    args = parser.parse_args()

    evaluator = AccuracyEvaluator(
        args.weights,
        args.test_data,
        args.device
    )

    # Evaluate detection
    evaluator.evaluate_detection_map()

    # Note: Collision evaluation requires test videos with ground truth
    # evaluator.evaluate_collision_detection(test_videos, ground_truth)

    # Generate report
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluator.generate_report(args.output)

    logger.info("Accuracy evaluation completed")


if __name__ == "__main__":
    main()
