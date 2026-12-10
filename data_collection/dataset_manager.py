#!/usr/bin/env python3
"""
数据集管理器 - 统一管理和统计所有数据源
"""
import os
import json
from pathlib import Path
from collections import defaultdict
import cv2
from tqdm import tqdm
import shutil

class DatasetManager:
    """数据集管理器"""

    def __init__(self, datasets_dir: str):
        self.datasets_dir = Path(datasets_dir)
        self.raw_dir = self.datasets_dir / 'raw'
        self.processed_dir = self.datasets_dir / 'processed'
        self.final_dir = self.datasets_dir / 'final'

        self.final_dir.mkdir(parents=True, exist_ok=True)

    def collect_statistics(self) -> dict:
        """收集数据集统计信息"""
        stats = {
            'sources': {},
            'total_images': 0,
            'total_videos': 0,
            'image_resolutions': defaultdict(int),
            'file_sizes': [],
        }

        # 统计各数据源
        sources = ['coco', 'open_images', 'youtube', 'bilibili', 'video_frames', 'augmented']

        for source in sources:
            source_stats = self._analyze_source(source)
            if source_stats:
                stats['sources'][source] = source_stats
                stats['total_images'] += source_stats.get('image_count', 0)
                stats['total_videos'] += source_stats.get('video_count', 0)

        return stats

    def _analyze_source(self, source: str) -> dict:
        """分析单个数据源"""
        source_dir = self.processed_dir / source

        if not source_dir.exists():
            return None

        stats = {
            'image_count': 0,
            'video_count': 0,
            'total_size_mb': 0,
            'resolutions': defaultdict(int),
        }

        # 查找图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []

        for ext in image_extensions:
            image_files.extend(source_dir.rglob(f'*{ext}'))

        stats['image_count'] = len(image_files)

        # 采样分析（避免处理所有图像）
        sample_size = min(100, len(image_files))
        if sample_size > 0:
            import random
            sample_files = random.sample(image_files, sample_size)

            for img_path in sample_files:
                try:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        h, w = img.shape[:2]
                        resolution = f'{w}x{h}'
                        stats['resolutions'][resolution] += 1

                    # 文件大小
                    size_mb = img_path.stat().st_size / (1024 * 1024)
                    stats['total_size_mb'] += size_mb

                except Exception:
                    pass

            # 推算总大小
            if sample_size > 0:
                avg_size = stats['total_size_mb'] / sample_size
                stats['total_size_mb'] = avg_size * len(image_files)

        # 查找视频文件
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
        video_files = []

        for ext in video_extensions:
            video_files.extend(source_dir.rglob(f'*{ext}'))

        stats['video_count'] = len(video_files)

        return stats

    def merge_datasets(self, train_ratio: float = 0.8):
        """合并所有数据集并划分训练/验证集"""
        print("=" * 60)
        print("合并数据集")
        print("=" * 60)

        # 创建最终目录
        train_dir = self.final_dir / 'train' / 'images'
        val_dir = self.final_dir / 'val' / 'images'

        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        # 收集所有图像
        all_images = []
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

        for ext in image_extensions:
            all_images.extend(self.processed_dir.rglob(f'*{ext}'))

        print(f"找到 {len(all_images)} 张图像")

        if not all_images:
            print("没有找到图像")
            return

        # 打乱并划分
        import random
        random.shuffle(all_images)

        split_idx = int(len(all_images) * train_ratio)
        train_images = all_images[:split_idx]
        val_images = all_images[split_idx:]

        print(f"训练集: {len(train_images)} 张")
        print(f"验证集: {len(val_images)} 张")

        # 复制文件
        print("\n复制训练集...")
        for i, img_path in enumerate(tqdm(train_images)):
            dest_path = train_dir / f'train_{i:06d}{img_path.suffix}'
            shutil.copy2(img_path, dest_path)

        print("复制验证集...")
        for i, img_path in enumerate(tqdm(val_images)):
            dest_path = val_dir / f'val_{i:06d}{img_path.suffix}'
            shutil.copy2(img_path, dest_path)

        print("\n数据集合并完成！")

    def generate_report(self):
        """生成数据集报告"""
        print("=" * 60)
        print("生成数据集报告")
        print("=" * 60)

        stats = self.collect_statistics()

        # 打印报告
        print("\n数据集统计:")
        print(f"  总图像数: {stats['total_images']}")
        print(f"  总视频数: {stats['total_videos']}")

        print("\n各数据源:")
        for source, source_stats in stats['sources'].items():
            print(f"\n  {source}:")
            print(f"    图像: {source_stats['image_count']}")
            print(f"    视频: {source_stats['video_count']}")
            print(f"    大小: {source_stats['total_size_mb']:.2f} MB")

            if source_stats['resolutions']:
                print(f"    主要分辨率:")
                sorted_res = sorted(
                    source_stats['resolutions'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:3]
                for res, count in sorted_res:
                    print(f"      {res}: {count}")

        # 保存JSON报告
        report_path = self.datasets_dir / 'statistics.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False, default=str)

        print(f"\n报告保存至: {report_path}")

        print("\n" + "=" * 60)
        print("报告生成完成！")
        print("=" * 60)

    def run_full_pipeline(self):
        """运行完整流程"""
        print("=" * 60)
        print("数据集管理器 - 完整流程")
        print("=" * 60)

        # 1. 生成统计报告
        self.generate_report()

        # 2. 合并数据集
        self.merge_datasets()

        print("\n" + "=" * 60)
        print("所有操作完成！")
        print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='数据集管理')
    parser.add_argument('--datasets-dir', type=str, default='../datasets',
                        help='数据集目录')
    parser.add_argument('--action', type=str, choices=['stats', 'merge', 'full'],
                        default='full', help='执行的操作')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='训练集比例')

    args = parser.parse_args()

    manager = DatasetManager(args.datasets_dir)

    if args.action == 'stats':
        manager.generate_report()
    elif args.action == 'merge':
        manager.merge_datasets(args.train_ratio)
    else:
        manager.run_full_pipeline()
