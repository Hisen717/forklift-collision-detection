#!/usr/bin/env python3
"""
数据收集进度跟踪器
"""
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict

class ProgressTracker:
    """进度跟踪器"""

    def __init__(self, datasets_dir: str):
        self.datasets_dir = Path(datasets_dir)
        self.progress_file = self.datasets_dir / 'collection_progress.json'
        self.progress = self.load_progress()

    def load_progress(self) -> dict:
        """加载进度"""
        if self.progress_file.exists():
            with open(self.progress_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {
            'started_at': datetime.now().isoformat(),
            'phases': {},
            'sources': {},
            'total_images': 0,
            'total_videos': 0,
        }

    def save_progress(self):
        """保存进度"""
        self.progress['updated_at'] = datetime.now().isoformat()
        with open(self.progress_file, 'w', encoding='utf-8') as f:
            json.dump(self.progress, f, indent=2, ensure_ascii=False)

    def update_phase(self, phase: str, status: str, details: dict = None):
        """更新阶段状态"""
        self.progress['phases'][phase] = {
            'status': status,
            'updated_at': datetime.now().isoformat(),
            'details': details or {}
        }
        self.save_progress()

    def update_source(self, source: str, images: int = 0, videos: int = 0):
        """更新数据源统计"""
        if source not in self.progress['sources']:
            self.progress['sources'][source] = {
                'images': 0,
                'videos': 0,
            }

        self.progress['sources'][source]['images'] += images
        self.progress['sources'][source]['videos'] += videos

        # 更新总计
        self.progress['total_images'] = sum(
            s['images'] for s in self.progress['sources'].values()
        )
        self.progress['total_videos'] = sum(
            s['videos'] for s in self.progress['sources'].values()
        )

        self.save_progress()

    def get_summary(self) -> str:
        """获取进度摘要"""
        lines = []
        lines.append("="*60)
        lines.append("数据收集进度")
        lines.append("="*60)

        # 总体进度
        lines.append(f"\n总图像数: {self.progress['total_images']}")
        lines.append(f"总视频数: {self.progress['total_videos']}")

        # 各阶段
        if self.progress['phases']:
            lines.append("\n阶段进度:")
            for phase, info in self.progress['phases'].items():
                status = info['status']
                lines.append(f"  {phase}: {status}")

        # 各数据源
        if self.progress['sources']:
            lines.append("\n数据源:")
            for source, stats in self.progress['sources'].items():
                lines.append(f"  {source}:")
                lines.append(f"    图像: {stats['images']}")
                lines.append(f"    视频: {stats['videos']}")

        lines.append("="*60)

        return '\n'.join(lines)

    def print_summary(self):
        """打印进度摘要"""
        print(self.get_summary())


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='查看数据收集进度')
    parser.add_argument('--datasets-dir', type=str, default='../datasets',
                        help='数据集目录')

    args = parser.parse_args()

    tracker = ProgressTracker(args.datasets_dir)
    tracker.print_summary()
