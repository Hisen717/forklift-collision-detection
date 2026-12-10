"""
Synthetic data generator for collision detection training
"""

import numpy as np
import cv2
import json
from pathlib import Path
from typing import List, Dict, Tuple

class SyntheticDataGenerator:
    """Generate synthetic images and annotations for training"""

    def __init__(self, output_dir: str = "simulation/output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_scene(self,
                       scenario: Dict,
                       frame_count: int = 100,
                       image_size: Tuple[int, int] = (640, 480)) -> List[Dict]:
        """Generate a sequence of frames for a scenario"""
        frames = []

        for frame_idx in range(frame_count):
            # Create blank image
            img = np.ones((image_size[1], image_size[0], 3), dtype=np.uint8) * 200

            annotations = []

            # Update object positions
            for obj in scenario["objects"]:
                position = self._calculate_position(obj, frame_idx)
                bbox = self._draw_object(img, obj["type"], position)

                annotations.append({
                    "class": obj["type"],
                    "bbox": bbox,
                    "frame": frame_idx
                })

            # Save frame
            frame_path = self.output_dir / f"frame_{frame_idx:04d}.jpg"
            cv2.imwrite(str(frame_path), img)

            frames.append({
                "image": str(frame_path),
                "annotations": annotations,
                "scenario": scenario.get("description", ""),
                "risk_level": scenario.get("risk_level", "unknown")
            })

        return frames

    def _calculate_position(self, obj: Dict, frame_idx: int) -> Tuple[int, int]:
        """Calculate object position at given frame"""
        start_pos = obj["start_position"]
        velocity = obj["velocity"]

        x = int(start_pos[0] + velocity[0] * frame_idx * 10)
        y = int(start_pos[1] + velocity[1] * frame_idx * 10)

        return (x, y)

    def _draw_object(self, img: np.ndarray, obj_type: str, position: Tuple[int, int]) -> List[int]:
        """Draw object on image and return bounding box"""
        x, y = position

        if obj_type == "forklift":
            # Draw simplified forklift
            color = (0, 165, 255)  # Orange
            width, height = 80, 60
        elif obj_type == "person":
            # Draw simplified person
            color = (0, 255, 0)  # Green
            width, height = 40, 80
        else:
            color = (128, 128, 128)
            width, height = 50, 50

        # Draw rectangle
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img.shape[1], x + width), min(img.shape[0], y + height)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

        return [x1, y1, x2, y2]

    def generate_dataset(self, scenarios: Dict, samples_per_scenario: int = 10):
        """Generate complete dataset from scenarios"""
        dataset = []

        for scenario_name, scenario in scenarios.items():
            print(f"Generating {samples_per_scenario} samples for {scenario_name}...")

            for sample_idx in range(samples_per_scenario):
                frames = self.generate_scene(scenario)
                dataset.extend(frames)

        # Save annotations
        annotations_path = self.output_dir / "annotations.json"
        with open(annotations_path, "w") as f:
            json.dump(dataset, f, indent=2)

        print(f"Generated {len(dataset)} frames")
        print(f"Annotations saved to {annotations_path}")

        return dataset

if __name__ == "__main__":
    from scenarios.collision_scenarios import SCENARIOS

    generator = SyntheticDataGenerator()
    generator.generate_dataset(SCENARIOS, samples_per_scenario=5)
