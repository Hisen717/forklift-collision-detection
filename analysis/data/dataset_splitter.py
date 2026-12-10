"""
数据集划分模块 - 训练/验证/测试集划分
"""
import numpy as np
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split
import json
from pathlib import Path


class DatasetSplitter:
    """数据集划分器"""

    def __init__(self, train_ratio: float = 0.7, val_ratio: float = 0.2, test_ratio: float = 0.1,
                 random_seed: int = 42):
        """
        Args:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            random_seed: 随机种子
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为1"

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

    def split(self, video_infos: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        划分数据集，保持类别平衡

        Args:
            video_infos: 视频信息列表

        Returns:
            train_set, val_set, test_set
        """
        # 按标签分组
        normal_videos = [v for v in video_infos if v['label'] == 0]
        collision_videos = [v for v in video_infos if v['label'] == 1]

        # 分别划分正常和碰撞视频
        train_normal, val_test_normal = train_test_split(
            normal_videos,
            test_size=(self.val_ratio + self.test_ratio),
            random_state=self.random_seed
        )

        val_normal, test_normal = train_test_split(
            val_test_normal,
            test_size=self.test_ratio / (self.val_ratio + self.test_ratio),
            random_state=self.random_seed
        )

        train_collision, val_test_collision = train_test_split(
            collision_videos,
            test_size=(self.val_ratio + self.test_ratio),
            random_state=self.random_seed
        )

        val_collision, test_collision = train_test_split(
            val_test_collision,
            test_size=self.test_ratio / (self.val_ratio + self.test_ratio),
            random_state=self.random_seed
        )

        # 合并
        train_set = train_normal + train_collision
        val_set = val_normal + val_collision
        test_set = test_normal + test_collision

        # 打乱顺序
        np.random.seed(self.random_seed)
        np.random.shuffle(train_set)
        np.random.shuffle(val_set)
        np.random.shuffle(test_set)

        return train_set, val_set, test_set

    def save_splits(self, train_set: List[Dict], val_set: List[Dict], test_set: List[Dict],
                    output_dir: str):
        """保存划分结果"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        splits = {
            'train': train_set,
            'val': val_set,
            'test': test_set
        }

        for split_name, split_data in splits.items():
            output_file = output_dir / f'{split_name}_split.json'
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(split_data, f, ensure_ascii=False, indent=2)

        # 保存统计信息
        stats = {
            'train': {
                'total': len(train_set),
                'normal': sum(1 for v in train_set if v['label'] == 0),
                'collision': sum(1 for v in train_set if v['label'] == 1)
            },
            'val': {
                'total': len(val_set),
                'normal': sum(1 for v in val_set if v['label'] == 0),
                'collision': sum(1 for v in val_set if v['label'] == 1)
            },
            'test': {
                'total': len(test_set),
                'normal': sum(1 for v in test_set if v['label'] == 0),
                'collision': sum(1 for v in test_set if v['label'] == 1)
            }
        }

        stats_file = output_dir / 'split_stats.json'
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"数据集划分完成，保存到: {output_dir}")
        print(f"训练集: {stats['train']}")
        print(f"验证集: {stats['val']}")
        print(f"测试集: {stats['test']}")

    @staticmethod
    def load_splits(split_dir: str) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """加载已保存的划分"""
        split_dir = Path(split_dir)

        with open(split_dir / 'train_split.json', 'r', encoding='utf-8') as f:
            train_set = json.load(f)

        with open(split_dir / 'val_split.json', 'r', encoding='utf-8') as f:
            val_set = json.load(f)

        with open(split_dir / 'test_split.json', 'r', encoding='utf-8') as f:
            test_set = json.load(f)

        return train_set, val_set, test_set
