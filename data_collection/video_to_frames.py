#!/usr/bin/env python3
"""
视频抽帧工具 - 将视频转换为训练图像
"""
import cv2
import os
from pathlib import Path
from tqdm import tqdm
import hashlib
import json

class VideoFrameExtractor:
    """视频抽帧器"""

    def __init__(self, video_dir: str, output_dir: str, fps: float = 1.0):
        """
        Args:
            video_dir: 视频目录
            output_dir: 输出目录
            fps: 抽帧频率（每秒帧数）
        """
        self.video_dir = Path(video_dir)
        self.output_dir = Path(output_dir)
        self.fps = fps

        self.frames_dir = self.output_dir / 'processed' / 'video_frames'
        self.frames_dir.mkdir(parents=True, exist_ok=True)

    def get_video_files(self) -> list:
        """获取所有视频文件"""
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
        video_files = []

        for ext in video_extensions:
            video_files.extend(self.video_dir.rglob(f'*{ext}'))

        return video_files

    def extract_frames(self, video_path: Path) -> dict:
        """从视频中抽取帧"""
        video_name = video_path.stem
        output_subdir = self.frames_dir / video_name
        output_subdir.mkdir(exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"无法打开视频: {video_path}")
            return {'success': False, 'frames': 0}

        # 获取视频信息
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps if video_fps > 0 else 0

        # 计算抽帧间隔
        frame_interval = int(video_fps / self.fps) if video_fps > 0 else 1

        print(f"\n处理视频: {video_name}")
        print(f"  FPS: {video_fps:.2f}, 总帧数: {total_frames}, 时长: {duration:.2f}s")
        print(f"  抽帧间隔: {frame_interval} 帧")

        extracted = 0
        frame_idx = 0
        saved_hashes = set()  # 用于去重

        with tqdm(total=total_frames, desc=f"抽帧 {video_name}") as pbar:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                # 按间隔抽帧
                if frame_idx % frame_interval == 0:
                    # 计算帧的哈希值用于去重
                    frame_hash = hashlib.md5(frame.tobytes()).hexdigest()[:16]

                    if frame_hash not in saved_hashes:
                        # 保存帧
                        frame_filename = f'{video_name}_frame_{extracted:06d}_{frame_hash}.jpg'
                        frame_path = output_subdir / frame_filename

                        cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                        saved_hashes.add(frame_hash)
                        extracted += 1

                frame_idx += 1
                pbar.update(1)

        cap.release()

        print(f"  提取 {extracted} 帧")

        return {
            'success': True,
            'frames': extracted,
            'video_fps': video_fps,
            'duration': duration,
        }

    def run(self):
        """执行抽帧流程"""
        print("=" * 60)
        print("视频抽帧工具")
        print("=" * 60)

        video_files = self.get_video_files()
        print(f"找到 {len(video_files)} 个视频文件")

        if not video_files:
            print("没有找到视频文件")
            return

        results = {}
        total_frames = 0

        for video_path in video_files:
            result = self.extract_frames(video_path)
            results[video_path.name] = result

            if result['success']:
                total_frames += result['frames']

        # 保存统计信息
        stats_path = self.output_dir / 'processed' / 'video_frames_stats.json'
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 60)
        print(f"抽帧完成！总共提取 {total_frames} 帧")
        print(f"统计信息保存至: {stats_path}")
        print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='从视频中抽取帧')
    parser.add_argument('--video-dir', type=str, required=True,
                        help='视频目录')
    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--fps', type=float, default=1.0,
                        help='抽帧频率（每秒帧数）')

    args = parser.parse_args()

    extractor = VideoFrameExtractor(args.video_dir, args.output, args.fps)
    extractor.run()
