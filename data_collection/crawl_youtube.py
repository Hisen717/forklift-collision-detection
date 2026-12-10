#!/usr/bin/env python3
"""
YouTube视频爬虫 - 叉车和仓库相关视频
"""
import os
import json
from pathlib import Path
from tqdm import tqdm
import yt_dlp
import subprocess

class YouTubeCrawler:
    """YouTube视频爬虫"""

    # 搜索关键词
    SEARCH_QUERIES = [
        'forklift warehouse operation',
        'forklift safety training',
        'warehouse forklift accident',
        'forklift near miss',
        'industrial warehouse operations',
        'forklift loading unloading',
    ]

    def __init__(self, output_dir: str, max_videos_per_query: int = 10):
        self.output_dir = Path(output_dir)
        self.max_videos = max_videos_per_query

        self.video_dir = self.output_dir / 'raw' / 'youtube' / 'videos'
        self.metadata_dir = self.output_dir / 'raw' / 'youtube' / 'metadata'

        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def search_videos(self, query: str) -> list:
        """搜索视频"""
        print(f"搜索: {query}")

        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': True,
            'force_generic_extractor': False,
        }

        search_url = f'ytsearch{self.max_videos}:{query}'

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                result = ydl.extract_info(search_url, download=False)

                if 'entries' in result:
                    videos = []
                    for entry in result['entries']:
                        if entry:
                            videos.append({
                                'id': entry.get('id'),
                                'title': entry.get('title'),
                                'url': entry.get('url'),
                                'duration': entry.get('duration'),
                                'view_count': entry.get('view_count'),
                            })
                    return videos

        except Exception as e:
            print(f"搜索失败: {e}")

        return []

    def download_video(self, video_info: dict) -> bool:
        """下载视频"""
        video_id = video_info['id']
        output_path = self.video_dir / f'{video_id}.mp4'

        if output_path.exists():
            print(f"视频已存在: {video_id}")
            return True

        ydl_opts = {
            'format': 'best[height<=720]',  # 限制分辨率节省空间
            'outtmpl': str(self.video_dir / f'{video_id}.%(ext)s'),
            'quiet': True,
            'no_warnings': True,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([f'https://www.youtube.com/watch?v={video_id}'])

            # 保存元数据
            metadata_path = self.metadata_dir / f'{video_id}.json'
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(video_info, f, indent=2, ensure_ascii=False)

            return True

        except Exception as e:
            print(f"下载失败 {video_id}: {e}")
            return False

    def run(self):
        """执行爬取流程"""
        print("=" * 60)
        print("YouTube视频爬虫")
        print("=" * 60)

        all_videos = []

        # 搜索视频
        for query in self.SEARCH_QUERIES:
            videos = self.search_videos(query)
            print(f"找到 {len(videos)} 个视频")
            all_videos.extend(videos)

        # 去重
        unique_videos = {v['id']: v for v in all_videos}.values()
        print(f"\n总共 {len(unique_videos)} 个唯一视频")

        # 下载视频
        downloaded = 0
        for video in tqdm(list(unique_videos), desc="下载视频"):
            if self.download_video(video):
                downloaded += 1

        print(f"\n成功下载 {downloaded}/{len(unique_videos)} 个视频")

        # 保存视频列表
        video_list_path = self.output_dir / 'raw' / 'youtube' / 'video_list.json'
        with open(video_list_path, 'w', encoding='utf-8') as f:
            json.dump(list(unique_videos), f, indent=2, ensure_ascii=False)

        print(f"视频列表保存至: {video_list_path}")

        print("\n" + "=" * 60)
        print("YouTube爬取完成！")
        print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='爬取YouTube视频')
    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--max-videos', type=int, default=10,
                        help='每个查询最大视频数')

    args = parser.parse_args()

    crawler = YouTubeCrawler(args.output, args.max_videos)
    crawler.run()
