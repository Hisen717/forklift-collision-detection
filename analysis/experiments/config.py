"""
实验配置文件
定义实验的各种参数和设置
"""

from dataclasses import dataclass
from typing import List, Dict, Optional


@dataclass
class ExperimentConfig:
    """实验配置"""

    # 基础配置
    experiment_name: str = "forklift_collision_detection"
    output_dir: str = "./experiment_results"
    seed: int = 42

    # 模型配置
    num_classes: int = 24
    model_path: Optional[str] = None

    # 数据配置
    data_dir: str = "./datasets"
    batch_size: int = 32
    num_workers: int = 4

    # 设备配置
    device: str = "cuda"
    use_mixed_precision: bool = True

    # 评估配置
    run_base_evaluation: bool = True
    run_ablation_study: bool = True
    run_benchmark: bool = True
    generate_visualizations: bool = True

    # 性能要求
    target_inference_time_min: float = 5.0  # 秒
    target_inference_time_max: float = 15.0  # 秒
    min_fps: float = 1.0
    target_accuracy: float = 0.85
    target_f1: float = 0.80

    # 消融实验配置
    ablation_experiments: List[str] = None

    # 基准测试配置
    benchmark_scenarios: List[str] = None

    def __post_init__(self):
        if self.ablation_experiments is None:
            self.ablation_experiments = [
                "baseline",
                "video_only",
                "sensor_only",
                "no_temporal",
                "no_contrastive",
                "single_camera",
                "no_attention",
                "no_environment",
                "minimal"
            ]

        if self.benchmark_scenarios is None:
            self.benchmark_scenarios = [
                "low_complexity",
                "medium_complexity",
                "high_complexity",
                "high_resolution",
                "low_resolution",
                "high_fps",
                "realtime"
            ]


# 24类碰撞原因类别名称
COLLISION_CLASSES = [
    "VIS001_后方盲区",
    "VIS002_货叉遮挡视线",
    "VIS003_转角盲区",
    "SPD001_超速行驶",
    "SPD002_刹车不及时",
    "SPD003_转弯速度过快",
    "PED001_行人违规穿行",
    "PED002_行人未注意叉车",
    "CAR001_货物超载",
    "CAR002_货物不稳",
    "CAR003_货叉高度不当",
    "ENV001_地面湿滑",
    "ENV002_照明不足",
    "ENV003_通道狭窄",
    "ENV004_障碍物遮挡",
    "OPR001_疲劳驾驶",
    "OPR002_注意力分散",
    "OPR003_操作不当",
    "OPR004_判断失误",
    "EQP001_刹车系统故障",
    "EQP002_转向系统故障",
    "EQP003_传感器故障",
    "PRO001_未按规定路线行驶",
    "PRO002_未进行安全检查",
]


# 默认配置
DEFAULT_CONFIG = ExperimentConfig()
