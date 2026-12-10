# Simulation Environment

Synthetic data generation and scenario simulation for collision detection system.

## Overview

This simulation environment generates synthetic training and testing data for various collision scenarios between forklifts and pedestrians.

## Features

- **Scenario-based generation** - Predefined collision scenarios
- **Configurable parameters** - Adjust object speeds, trajectories, risk levels
- **Annotation export** - COCO format for training
- **Batch processing** - Generate large datasets efficiently

## Quick Start

```bash
# Install dependencies
pip install numpy opencv-python

# Generate data
cd simulation/data-generator
python generator.py
```

## Scenarios

### Available Scenarios

1. **Head-on Collision**
   - Risk: High
   - Description: Forklift and person moving directly toward each other
   - Collision time: ~5 seconds

2. **Blind Corner**
   - Risk: High
   - Description: Forklift turning with person in blind spot
   - Collision time: ~4.5 seconds

3. **Crossing Path**
   - Risk: Medium
   - Description: Person crossing forklift's path perpendicularly
   - Collision time: ~3 seconds

4. **Rear Approach**
   - Risk: Medium
   - Description: Forklift approaching person from behind
   - Collision time: ~8 seconds

5. **Safe Distance**
   - Risk: Low
   - Description: Adequate separation maintained
   - No collision

## Usage

### Basic Generation

```python
from data_generator.generator import SyntheticDataGenerator
from scenarios.collision_scenarios import SCENARIOS

generator = SyntheticDataGenerator(output_dir="output")
dataset = generator.generate_dataset(SCENARIOS, samples_per_scenario=10)
```

### Custom Scenario

```python
custom_scenario = {
    "description": "Custom collision scenario",
    "objects": [
        {
            "type": "forklift",
            "start_position": [0, 0],
            "velocity": [2.0, 0],
            "trajectory": "linear"
        },
        {
            "type": "person",
            "start_position": [10, 5],
            "velocity": [-1.0, -0.5],
            "trajectory": "linear"
        }
    ],
    "risk_level": "high"
}

frames = generator.generate_scene(custom_scenario, frame_count=50)
```

## Output Format

Generated data structure:

```
simulation/output/
├── frame_0000.jpg
├── frame_0001.jpg
├── ...
└── annotations.json
```

Annotation format:

```json
[
  {
    "image": "output/frame_0000.jpg",
    "annotations": [
      {
        "class": "forklift",
        "bbox": [100, 150, 180, 210],
        "frame": 0
      },
      {
        "class": "person",
        "bbox": [300, 200, 340, 280],
        "frame": 0
      }
    ],
    "scenario": "head_on_collision",
    "risk_level": "high"
  }
]
```

## Advanced Features

### Trajectory Types

- `linear` - Straight line motion
- `turn_right` - 90-degree right turn
- `turn_left` - 90-degree left turn
- `curved` - Smooth curved path

### Risk Levels

- `high` - Imminent collision (< 5 seconds)
- `medium` - Potential collision (5-10 seconds)
- `low` - Safe distance maintained

## Future Enhancements

- [ ] 3D simulation using Unity/Unreal Engine
- [ ] Physics-based motion
- [ ] Realistic lighting and shadows
- [ ] Multiple camera angles
- [ ] Environmental variations (weather, lighting)
- [ ] More object types (obstacles, vehicles)
- [ ] Real-time visualization

## Integration with Training

Use generated data for:

1. **Model training** - Augment real-world data
2. **Edge case testing** - Rare scenarios
3. **Benchmarking** - Consistent test set
4. **Ablation studies** - Controlled experiments

## Contributing

To add new scenarios:

1. Define scenario in `scenarios/collision_scenarios.py`
2. Test generation with small sample
3. Validate annotations
4. Document scenario parameters
