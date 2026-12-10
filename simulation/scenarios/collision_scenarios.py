"""
Collision scenario definitions for simulation
"""

SCENARIOS = {
    "head_on_collision": {
        "description": "Forklift and person moving towards each other",
        "objects": [
            {
                "type": "forklift",
                "start_position": [0, 0],
                "velocity": [1.5, 0],
                "trajectory": "linear"
            },
            {
                "type": "person",
                "start_position": [10, 0],
                "velocity": [-1.0, 0],
                "trajectory": "linear"
            }
        ],
        "collision_time": 5.0,
        "risk_level": "high"
    },

    "blind_corner": {
        "description": "Forklift turning corner with person in blind spot",
        "objects": [
            {
                "type": "forklift",
                "start_position": [0, 0],
                "velocity": [1.0, 0],
                "trajectory": "turn_right"
            },
            {
                "type": "person",
                "start_position": [5, -2],
                "velocity": [0, 0.5],
                "trajectory": "linear"
            }
        ],
        "collision_time": 4.5,
        "risk_level": "high"
    },

    "crossing_path": {
        "description": "Person crossing forklift path",
        "objects": [
            {
                "type": "forklift",
                "start_position": [0, 0],
                "velocity": [2.0, 0],
                "trajectory": "linear"
            },
            {
                "type": "person",
                "start_position": [5, -3],
                "velocity": [0, 1.0],
                "trajectory": "linear"
            }
        ],
        "collision_time": 3.0,
        "risk_level": "medium"
    },

    "rear_approach": {
        "description": "Forklift approaching person from behind",
        "objects": [
            {
                "type": "forklift",
                "start_position": [0, 0],
                "velocity": [1.5, 0],
                "trajectory": "linear"
            },
            {
                "type": "person",
                "start_position": [8, 0],
                "velocity": [0.5, 0],
                "trajectory": "linear"
            }
        ],
        "collision_time": 8.0,
        "risk_level": "medium"
    },

    "safe_distance": {
        "description": "Safe scenario with adequate distance",
        "objects": [
            {
                "type": "forklift",
                "start_position": [0, 0],
                "velocity": [1.0, 0],
                "trajectory": "linear"
            },
            {
                "type": "person",
                "start_position": [0, 5],
                "velocity": [1.0, 0],
                "trajectory": "linear"
            }
        ],
        "collision_time": None,
        "risk_level": "low"
    }
}
