#!/usr/bin/env python3
"""
B站视频爬虫 - 叉车和仓库相关视频
"""
import os
import json
import subprocess
from pathlib import Path
from tqdm import tqdm
import requests
import time
import random

class BilibiliCrawler:
    """B站视频爬虫"""

    # 搜索关键词
    SEARCH_QUERIES = [
        '叉车作业',
        '叉车安全',
        '仓库管理',
        '叉车培训',
        '物流仓储',
        '叉车操作',
    ]

    SEARCH_API = 'https://api.bilibili.com/x/web-interface/search/type'

    # User-Agent池
    USER_AGENTS = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
    ]

    def __init__(self, output_dir: str, max_videos_per_query: int = 10):
        self.output_dir = Path(output_dir)
        self.max_videos = max_videos_per_query

        self.video_dir = self.output_dir / 'raw' / 'bilibili' / 'videos'
        self.metadata_dir = self.output_dir / 'raw' / 'bilibili' / 'metadata'

        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def _get_headers(self):
        """获取随机User-Agent的请求头"""
        return {
            'User-Agent': random.choice(self.USER_AGENTS),
            'Referer': 'https://www.bilibili.com',
        }

    def search_videos(self, query: str) -> list:
        """搜索视频"""
        print(f"搜索: {query}")

        params = {
            'search_type': 'video',
            'keyword': query,
            'page': 1,
            'page_size': self.max_videos,
            'order': 'totalrank',  # 按综合排序
        }

        try:
            response = requests.get(
                self.SEARCH_API,
                params=params,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()

            data = response.json()

            if data['code'] == 0 and 'data' in data:
                results = data['data'].get('result', [])

                videos = []
                for item in results:
                    videos.append({
                        'bvid': item.get('bvid'),
                        'title': item.get('title'),
                        'author': item.get('author'),
                        'duration': item.get('duration'),
                        'play': item.get('play'),
                        'description': item.get('description'),
                    })

                return videos

        except Exception as e:
            print(f"搜索失败: {e}")

        return []

    def download_video(self, video_info: dict) -> bool:
        """使用you-get下载视频"""
        bvid = video_info['bvid']
        output_path = self.video_dir / f'{bvid}.mp4'

        if output_path.exists():
            print(f"视频已存在: {bvid}")
            return True

        video_url = f'https://www.bilibili.com/video/{bvid}'

        try:
            # 使用you-get下载
            cmd = [
                'you-get',
                '--format=dash-flv720',  # 720p质量
                '-o', str(self.video_dir),
                '-O', bvid,
                video_url
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode == 0:
                # 保存元数据
                metadata_path = self.metadata_dir / f'{bvid}.json'
                with open(metadata_path, 'w', encoding='utf-8') as f:
                    json.dump(video_info, f, indent=2, ensure_ascii=False)

                return True
            else:
                print(f"下载失败: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            print(f"下载超时: {bvid}")
            return False
        except FileNotFoundError:
            print("错误: 未安装you-get，请运行: pip install you-get")
            return False
        except Exception as e:
            print(f"下载失败 {bvid}: {e}")
            return False

    def run(self):
        """执行爬取流程"""
        print("=" * 60)
        print("B站视频爬虫")
        print("=" * 60)

        all_videos = []

        # 搜索视频
        for query in self.SEARCH_QUERIES:
            videos = self.search_videos(query)
            print(f"找到 {len(videos)} 个视频")
            all_videos.extend(videos)
            time.sleep(random.uniform(2, 4))  # 增加随机延迟，避免反爬

        # 去重
        unique_videos = {v['bvid']: v for v in all_videos if v.get('bvid')}.values()
        print(f"\n总共 {len(unique_videos)} 个唯一视频")

        # 下载视频
        downloaded = 0
        for video in tqdm(list(unique_videos), desc="下载视频"):
            if self.download_video(video):
                downloaded += 1
            time.sleep(random.uniform(3, 5))  # 增加随机延迟，避免反爬

        print(f"\n成功下载 {downloaded}/{len(unique_videos)} 个视频")

        # 保存视频列表
        video_list_path = self.output_dir / 'raw' / 'bilibili' / 'video_list.json'
        with open(video_list_path, 'w', encoding='utf-8') as f:
            json.dump(list(unique_videos), f, indent=2, ensure_ascii=False)

        print(f"视频列表保存至: {video_list_path}")

        print("\n" + "=" * 60)
        print("B站爬取完成！")
        print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='爬取B站视频')
    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--max-videos', type=int, default=10,
                        help='每个查询最大视频数')

    args = parser.parse_args()

    crawler = BilibiliCrawler(args.output, args.max_videos)
    crawler.run()
