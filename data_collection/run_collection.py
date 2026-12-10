#!/usr/bin/env python3
"""
数据收集主脚本 - 自动化执行所有数据收集任务
"""
import os
import sys
import argparse
import subprocess
from pathlib import Path
import time
import shutil
import json

class DataCollectionPipeline:
    """数据收集流水线"""

    def __init__(self, output_dir: str, budget_mode: bool = True):
        self.output_dir = Path(output_dir)
        self.budget_mode = budget_mode
        self.scripts_dir = Path(__file__).parent
        self.progress_file = self.output_dir / '.collection_progress.json'

    def _load_progress(self) -> dict:
        """加载进度"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        return {'completed_phases': [], 'last_update': None}

    def _save_progress(self, phase: int):
        """保存进度"""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            progress = self._load_progress()
            if phase not in progress['completed_phases']:
                progress['completed_phases'].append(phase)
            progress['last_update'] = time.strftime('%Y-%m-%d %H:%M:%S')

            with open(self.progress_file, 'w') as f:
                json.dump(progress, f, indent=2)
        except Exception as e:
            print(f"⚠️  保存进度失败: {e}")

    def _check_disk_space(self, required_gb: int = 50):
        """检查磁盘空间"""
        print("\n检查磁盘空间...")
        try:
            stat = shutil.disk_usage(self.output_dir.parent if self.output_dir.exists() else Path.cwd())
            free_gb = stat.free / (1024 ** 3)
            total_gb = stat.total / (1024 ** 3)

            print(f"可用空间: {free_gb:.1f} GB / {total_gb:.1f} GB")

            if free_gb < required_gb:
                print(f"⚠️  警告: 磁盘空间不足！")
                print(f"⚠️  需要: {required_gb} GB, 可用: {free_gb:.1f} GB")
                print(f"⚠️  建议: 清理磁盘空间或选择其他输出目录")
                response = input("是否继续? (y/N): ")
                if response.lower() != 'y':
                    print("已取消")
                    sys.exit(1)
            else:
                print(f"✓ 磁盘空间充足")

        except Exception as e:
            print(f"⚠️  磁盘空间检查失败: {e}")
            print("继续执行...")

    def run_script(self, script_name: str, args: list = None) -> bool:
        """运行脚本"""
        script_path = self.scripts_dir / script_name

        if not script_path.exists():
            print(f"脚本不存在: {script_path}")
            return False

        cmd = [sys.executable, str(script_path)]
        if args:
            cmd.extend(args)

        print(f"\n{'='*60}")
        print(f"执行: {script_name}")
        print(f"{'='*60}")

        try:
            result = subprocess.run(cmd, check=True)
            return result.returncode == 0
        except subprocess.CalledProcessError as e:
            print(f"执行失败: {e}")
            return False
        except KeyboardInterrupt:
            print("\n用户中断")
            return False

    def phase1_public_datasets(self):
        """阶段1: 下载公开数据集（70%数据来源）"""
        print("\n" + "="*60)
        print("阶段1: 公开数据集下载")
        print("="*60)

        progress = self._load_progress()
        if 1 in progress['completed_phases']:
            print("✓ 阶段1已完成，跳过")
            return

        # COCO数据集
        print("\n1.1 下载COCO数据集...")
        max_images = 1500 if self.budget_mode else 3000
        self.run_script('download_coco.py', [
            '--output', str(self.output_dir),
            '--max-images', str(max_images),
            '--workers', '8'
        ])

        self._save_progress(1)

        # Open Images数据集
        print("\n1.2 下载Open Images数据集...")
        max_images = 1000 if self.budget_mode else 2000
        self.run_script('download_open_images.py', [
            '--output', str(self.output_dir),
            '--max-images', str(max_images),
            '--workers', '8'
        ])

    def phase2_video_crawling(self):
        """阶段2: 视频爬取（20%数据来源）"""
        print("\n" + "="*60)
        print("阶段2: 视频爬取")
        print("="*60)

        progress = self._load_progress()
        if 2 in progress['completed_phases']:
            print("✓ 阶段2已完成，跳过")
            return

        # YouTube
        print("\n2.1 爬取YouTube视频...")
        max_videos = 5 if self.budget_mode else 15
        self.run_script('crawl_youtube.py', [
            '--output', str(self.output_dir),
            '--max-videos', str(max_videos)
        ])

        # B站
        print("\n2.2 爬取B站视频...")
        max_videos = 5 if self.budget_mode else 15
        self.run_script('crawl_bilibili.py', [
            '--output', str(self.output_dir),
            '--max-videos', str(max_videos)
        ])

        # 视频抽帧
        print("\n2.3 视频抽帧...")
        youtube_dir = self.output_dir / 'raw' / 'youtube' / 'videos'
        bilibili_dir = self.output_dir / 'raw' / 'bilibili' / 'videos'

        if youtube_dir.exists():
            self.run_script('video_to_frames.py', [
                '--video-dir', str(youtube_dir),
                '--output', str(self.output_dir),
                '--fps', '1.0'
            ])

        if bilibili_dir.exists():
            self.run_script('video_to_frames.py', [
                '--video-dir', str(bilibili_dir),
                '--output', str(self.output_dir),
                '--fps', '1.0'
            ])

        self._save_progress(2)

    def phase3_augmentation(self):
        """阶段3: 数据增强（10%数据来源）"""
        print("\n" + "="*60)
        print("阶段3: 数据增强")
        print("="*60)

        progress = self._load_progress()
        if 3 in progress['completed_phases']:
            print("✓ 阶段3已完成，跳过")
            return

        # 对COCO和Open Images数据进行增强
        coco_dir = self.output_dir / 'processed' / 'coco' / 'images'
        open_images_dir = self.output_dir / 'processed' / 'open_images' / 'images'

        aug_per_image = 2 if self.budget_mode else 3

        if coco_dir.exists():
            print("\n3.1 增强COCO图像...")
            self.run_script('data_augmentation.py', [
                '--input', str(coco_dir),
                '--output', str(self.output_dir),
                '--aug-per-image', str(aug_per_image),
                '--light'
            ])

        if open_images_dir.exists():
            print("\n3.2 增强Open Images图像...")
            self.run_script('data_augmentation.py', [
                '--input', str(open_images_dir),
                '--output', str(self.output_dir),
                '--aug-per-image', str(aug_per_image)
            ])

        self._save_progress(3)

    def phase4_management(self):
        """阶段4: 数据集管理和统计"""
        print("\n" + "="*60)
        print("阶段4: 数据集管理")
        print("="*60)

        progress = self._load_progress()
        if 4 in progress['completed_phases']:
            print("✓ 阶段4已完成，跳过")
            return

        self.run_script('dataset_manager.py', [
            '--datasets-dir', str(self.output_dir),
            '--action', 'full',
            '--train-ratio', '0.8'
        ])

        self._save_progress(4)

    def run_full_pipeline(self):
        """运行完整流水线"""
        start_time = time.time()

        print("="*60)
        print("叉车碰撞检测 - 数据收集流水线")
        print("="*60)
        print(f"输出目录: {self.output_dir}")
        print(f"预算模式: {'是' if self.budget_mode else '否'}")
        print("="*60)

        # 检查磁盘空间
        required_space = 30 if self.budget_mode else 60
        self._check_disk_space(required_space)

        try:
            # 阶段1: 公开数据集
            self.phase1_public_datasets()

            # 阶段2: 视频爬取
            self.phase2_video_crawling()

            # 阶段3: 数据增强
            self.phase3_augmentation()

            # 阶段4: 数据集管理
            self.phase4_management()

            elapsed = time.time() - start_time
            print("\n" + "="*60)
            print("数据收集完成！")
            print(f"总耗时: {elapsed/60:.2f} 分钟")
            print("="*60)

        except KeyboardInterrupt:
            print("\n\n流水线被用户中断")
        except Exception as e:
            print(f"\n\n流水线执行失败: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='叉车碰撞检测数据收集流水线',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 预算模式（推荐，约5000张图像）
  python run_collection.py --output ../datasets --budget

  # 完整模式（约10000张图像）
  python run_collection.py --output ../datasets

  # 仅执行特定阶段
  python run_collection.py --output ../datasets --phase 1
        """
    )

    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--budget', action='store_true',
                        help='预算模式（减少数据量）')
    parser.add_argument('--phase', type=int, choices=[1, 2, 3, 4],
                        help='仅执行特定阶段')

    args = parser.parse_args()

    pipeline = DataCollectionPipeline(args.output, args.budget)

    if args.phase:
        if args.phase == 1:
            pipeline.phase1_public_datasets()
        elif args.phase == 2:
            pipeline.phase2_video_crawling()
        elif args.phase == 3:
            pipeline.phase3_augmentation()
        elif args.phase == 4:
            pipeline.phase4_management()
    else:
        pipeline.run_full_pipeline()
