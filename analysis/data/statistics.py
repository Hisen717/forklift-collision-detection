"""
数据统计和报告生成模块
"""
import json
import pandas as pd
import numpy as np
from typing import List, Dict
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


class DataStatistics:
    """数据统计分析"""

    def __init__(self, video_infos: List[Dict]):
        self.video_infos = video_infos
        self.df = pd.DataFrame(video_infos)

    def generate_report(self, output_dir: str):
        """生成完整的数据统计报告"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        report = {
            'basic_stats': self._basic_statistics(),
            'label_distribution': self._label_distribution(),
            'collision_type_distribution': self._collision_type_distribution(),
            'video_duration_stats': self._video_duration_stats(),
            'resolution_stats': self._resolution_stats(),
            'fps_stats': self._fps_stats()
        }

        # 保存JSON报告
        report_file = output_dir / 'data_statistics.json'
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # 生成可视化图表
        self._generate_visualizations(output_dir)

        # 生成Markdown报告
        self._generate_markdown_report(report, output_dir)

        print(f"数据统计报告已生成: {output_dir}")
        return report

    def _basic_statistics(self) -> Dict:
        """基本统计信息"""
        return {
            'total_videos': len(self.video_infos),
            'normal_videos': int(self.df[self.df['label'] == 0].shape[0]),
            'collision_videos': int(self.df[self.df['label'] == 1].shape[0]),
            'total_duration_seconds': float(self.df['duration'].sum()),
            'total_frames': int(self.df['frame_count'].sum())
        }

    def _label_distribution(self) -> Dict:
        """标签分布"""
        label_counts = self.df['label'].value_counts().to_dict()
        return {
            'normal': int(label_counts.get(0, 0)),
            'collision': int(label_counts.get(1, 0)),
            'normal_ratio': float(label_counts.get(0, 0) / len(self.df)),
            'collision_ratio': float(label_counts.get(1, 0) / len(self.df))
        }

    def _collision_type_distribution(self) -> Dict:
        """碰撞类型分布"""
        type_counts = self.df['collision_type'].value_counts().to_dict()
        return {k: int(v) for k, v in type_counts.items()}

    def _video_duration_stats(self) -> Dict:
        """视频时长统计"""
        return {
            'mean': float(self.df['duration'].mean()),
            'std': float(self.df['duration'].std()),
            'min': float(self.df['duration'].min()),
            'max': float(self.df['duration'].max()),
            'median': float(self.df['duration'].median())
        }

    def _resolution_stats(self) -> Dict:
        """分辨率统计"""
        resolutions = self.df.apply(lambda x: f"{x['width']}x{x['height']}", axis=1)
        resolution_counts = resolutions.value_counts().to_dict()
        return {k: int(v) for k, v in resolution_counts.items()}

    def _fps_stats(self) -> Dict:
        """帧率统计"""
        return {
            'mean': float(self.df['fps'].mean()),
            'std': float(self.df['fps'].std()),
            'min': float(self.df['fps'].min()),
            'max': float(self.df['fps'].max()),
            'unique_fps': [float(x) for x in self.df['fps'].unique()]
        }

    def _generate_visualizations(self, output_dir: Path):
        """生成可视化图表"""
        plt.style.use('seaborn-v0_8-darkgrid')

        # 1. 标签分布饼图
        fig, ax = plt.subplots(figsize=(8, 6))
        label_counts = self.df['label'].value_counts()
        ax.pie(label_counts.values, labels=['Normal', 'Collision'], autopct='%1.1f%%')
        ax.set_title('Label Distribution')
        plt.savefig(output_dir / 'label_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 2. 碰撞类型分布柱状图
        fig, ax = plt.subplots(figsize=(12, 6))
        type_counts = self.df['collision_type'].value_counts()
        type_counts.plot(kind='bar', ax=ax)
        ax.set_title('Collision Type Distribution')
        ax.set_xlabel('Collision Type')
        ax.set_ylabel('Count')
        plt.xticks(rotation=45, ha='right')
        plt.savefig(output_dir / 'collision_type_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 3. 视频时长分布直方图
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(self.df['duration'], bins=30, edgecolor='black')
        ax.set_title('Video Duration Distribution')
        ax.set_xlabel('Duration (seconds)')
        ax.set_ylabel('Count')
        plt.savefig(output_dir / 'duration_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 4. 分辨率分布
        fig, ax = plt.subplots(figsize=(10, 6))
        resolutions = self.df.apply(lambda x: f"{x['width']}x{x['height']}", axis=1)
        resolution_counts = resolutions.value_counts()
        resolution_counts.plot(kind='bar', ax=ax)
        ax.set_title('Resolution Distribution')
        ax.set_xlabel('Resolution')
        ax.set_ylabel('Count')
        plt.xticks(rotation=45, ha='right')
        plt.savefig(output_dir / 'resolution_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()

    def _generate_markdown_report(self, report: Dict, output_dir: Path):
        """生成Markdown格式报告"""
        md_content = f"""# 叉车碰撞检测数据集统计报告

## 基本统计

- 总视频数: {report['basic_stats']['total_videos']}
- 正常视频: {report['basic_stats']['normal_videos']}
- 碰撞视频: {report['basic_stats']['collision_videos']}
- 总时长: {report['basic_stats']['total_duration_seconds']:.2f} 秒
- 总帧数: {report['basic_stats']['total_frames']}

## 标签分布

- 正常: {report['label_distribution']['normal']} ({report['label_distribution']['normal_ratio']:.2%})
- 碰撞: {report['label_distribution']['collision']} ({report['label_distribution']['collision_ratio']:.2%})

## 碰撞类型分布

"""
        for collision_type, count in report['collision_type_distribution'].items():
            md_content += f"- {collision_type}: {count}\n"

        md_content += f"""
## 视频时长统计

- 平均: {report['video_duration_stats']['mean']:.2f} 秒
- 标准差: {report['video_duration_stats']['std']:.2f} 秒
- 最小: {report['video_duration_stats']['min']:.2f} 秒
- 最大: {report['video_duration_stats']['max']:.2f} 秒
- 中位数: {report['video_duration_stats']['median']:.2f} 秒

## 分辨率统计

"""
        for resolution, count in report['resolution_stats'].items():
            md_content += f"- {resolution}: {count}\n"

        md_content += f"""
## 帧率统计

- 平均: {report['fps_stats']['mean']:.2f} fps
- 标准差: {report['fps_stats']['std']:.2f} fps
- 最小: {report['fps_stats']['min']:.2f} fps
- 最大: {report['fps_stats']['max']:.2f} fps

## 可视化图表

![标签分布](label_distribution.png)
![碰撞类型分布](collision_type_distribution.png)
![时长分布](duration_distribution.png)
![分辨率分布](resolution_distribution.png)
"""

        report_file = output_dir / 'DATA_STATISTICS_REPORT.md'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(md_content)
