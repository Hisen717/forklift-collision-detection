"""
预训练数据集下载脚本
精选高质量、规模适中的交通事故数据集
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from typing import Dict, List

class DatasetDownloader:
    """数据集下载器"""

    def __init__(self, output_dir: str = "datasets/pretrain"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 精选数据集配置（控制在1000-2000个视频）
        self.datasets = {
            "dota": {
                "name": "DoTA (Detection of Traffic Anomaly)",
                "github": "https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly",
                "estimated_size": "10-15 GB",
                "video_count": "~4677 (建议采样1000个)",
                "priority": "*****",
                "download_method": "github_clone"
            },
            "kaggle_car_crash": {
                "name": "Kaggle Car Crash Dataset",
                "url": "https://www.kaggle.com/datasets",
                "search_keywords": ["car crash", "accident detection", "traffic accident"],
                "estimated_size": "5-10 GB",
                "video_count": "~500-1000",
                "priority": "*****",
                "download_method": "kaggle_api"
            },
            "youtube_curated": {
                "name": "YouTube精选事故视频",
                "estimated_size": "2-5 GB",
                "video_count": "~200-500 (人工精选)",
                "priority": "****",
                "download_method": "youtube_dl"
            }
        }

    def print_dataset_info(self):
        """打印数据集信息"""
        print("\n" + "="*80)
        print("[INFO] 精选预训练数据集")
        print("="*80)

        for key, info in self.datasets.items():
            print(f"\n【{info['name']}】")
            print(f"  优先级: {info['priority']}")
            print(f"  视频数量: {info['video_count']}")
            print(f"  预估大小: {info['estimated_size']}")
            print(f"  下载方式: {info['download_method']}")
            if 'github' in info:
                print(f"  GitHub: {info['github']}")
            if 'url' in info:
                print(f"  URL: {info['url']}")

    def download_dota(self):
        """下载DoTA数据集"""
        print("\n" + "="*80)
        print("[DOWNLOAD] 下载 DoTA 数据集")
        print("="*80)

        dota_dir = self.output_dir / "dota"

        print("\n步骤1: 克隆GitHub仓库...")
        try:
            subprocess.run([
                "git", "clone",
                "https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly.git",
                str(dota_dir)
            ], check=True)
            print("[OK] 仓库克隆成功")
        except subprocess.CalledProcessError:
            print("[ERROR] 克隆失败，请手动访问: https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly")
            return False

        print("\n步骤2: 查看下载说明...")
        readme_path = dota_dir / "README.md"
        if readme_path.exists():
            print(f"[OK] 请查看 {readme_path} 获取详细下载说明")

        return True

    def setup_kaggle_api(self):
        """设置Kaggle API"""
        print("\n" + "="*80)
        print("[SETUP] 设置 Kaggle API")
        print("="*80)

        print("\n请按以下步骤操作：")
        print("1. 访问 https://www.kaggle.com/")
        print("2. 登录后，进入 Account -> API -> Create New API Token")
        print("3. 下载 kaggle.json 文件")
        print("4. 将 kaggle.json 放到以下位置：")
        print(f"   Windows: C:\\Users\\{os.getenv('USERNAME')}\\.kaggle\\kaggle.json")
        print("   Linux/Mac: ~/.kaggle/kaggle.json")

        kaggle_dir = Path.home() / ".kaggle"
        kaggle_json = kaggle_dir / "kaggle.json"

        if kaggle_json.exists():
            print(f"\n[OK] 找到 Kaggle 配置: {kaggle_json}")

            # 安装kaggle包
            print("\n安装 Kaggle API...")
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "kaggle"], check=True)
                print("[OK] Kaggle API 安装成功")
                return True
            except subprocess.CalledProcessError:
                print("[ERROR] 安装失败")
                return False
        else:
            print(f"\n[ERROR] 未找到 Kaggle 配置文件")
            print(f"请将 kaggle.json 放到: {kaggle_dir}")
            return False

    def search_kaggle_datasets(self):
        """搜索Kaggle数据集"""
        print("\n" + "="*80)
        print("[SEARCH] 搜索 Kaggle 事故检测数据集")
        print("="*80)

        keywords = ["car crash", "accident detection", "traffic accident", "car accident"]

        for keyword in keywords:
            print(f"\n搜索关键词: {keyword}")
            try:
                result = subprocess.run(
                    ["kaggle", "datasets", "list", "-s", keyword],
                    capture_output=True,
                    text=True,
                    check=True
                )
                print(result.stdout)
            except subprocess.CalledProcessError as e:
                print(f"[ERROR] 搜索失败: {e}")
            except FileNotFoundError:
                print("[ERROR] 未安装 Kaggle API，请先运行 setup_kaggle_api()")
                break

    def download_kaggle_dataset(self, dataset_name: str):
        """下载指定的Kaggle数据集"""
        print(f"\n下载数据集: {dataset_name}")

        output_path = self.output_dir / "kaggle" / dataset_name.replace("/", "_")
        output_path.mkdir(parents=True, exist_ok=True)

        try:
            subprocess.run([
                "kaggle", "datasets", "download",
                "-d", dataset_name,
                "-p", str(output_path),
                "--unzip"
            ], check=True)
            print(f"[OK] 下载成功: {output_path}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] 下载失败: {e}")
            return False

    def setup_youtube_dl(self):
        """设置YouTube下载工具"""
        print("\n" + "="*80)
        print("[SETUP] 设置 YouTube 下载工具")
        print("="*80)

        print("\n安装 yt-dlp...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "yt-dlp"], check=True)
            print("[OK] yt-dlp 安装成功")
            return True
        except subprocess.CalledProcessError:
            print("[ERROR] 安装失败")
            return False

    def create_youtube_playlist(self):
        """创建YouTube播放列表文件"""
        print("\n" + "="*80)
        print("[CREATE] 创建 YouTube 播放列表")
        print("="*80)

        # 精选高质量事故视频播放列表
        playlists = {
            "car_crashes": [
                "https://www.youtube.com/playlist?list=PLVBqPQIJJIz7YqZYdYN8xKqVqVqVqVqVq",  # 示例
            ],
            "near_miss": [
                # 添加近距离碰撞视频
            ],
            "dashcam_accidents": [
                # 添加行车记录仪事故视频
            ]
        }

        playlist_file = self.output_dir / "youtube_playlists.json"
        with open(playlist_file, 'w', encoding='utf-8') as f:
            json.dump(playlists, f, indent=2, ensure_ascii=False)

        print(f"[OK] 播放列表文件已创建: {playlist_file}")
        print("\n请手动编辑此文件，添加YouTube播放列表URL")
        print("推荐搜索关键词：")
        print("  - car crash compilation")
        print("  - dashcam accidents")
        print("  - near miss accidents")
        print("  - traffic accidents compilation")

        return playlist_file

    def download_from_youtube(self, playlist_file: str, max_videos: int = 500):
        """从YouTube下���视频"""
        print("\n" + "="*80)
        print(f"[DOWNLOAD] 从 YouTube 下载视频 (最多{max_videos}个)")
        print("="*80)

        with open(playlist_file, 'r', encoding='utf-8') as f:
            playlists = json.load(f)

        youtube_dir = self.output_dir / "youtube"
        youtube_dir.mkdir(parents=True, exist_ok=True)

        for category, urls in playlists.items():
            if not urls:
                continue

            category_dir = youtube_dir / category
            category_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n下载类别: {category}")
            for url in urls:
                print(f"  URL: {url}")
                try:
                    subprocess.run([
                        "yt-dlp",
                        "--max-downloads", str(max_videos),
                        "--format", "best[height<=720]",  # 限制分辨率节省空间
                        "--output", str(category_dir / "%(title)s.%(ext)s"),
                        url
                    ], check=True)
                    print(f"  [OK] 下载完成")
                except subprocess.CalledProcessError as e:
                    print(f"  [ERROR] 下载失败: {e}")

    def generate_download_guide(self):
        """生成下载指南"""
        guide_file = self.output_dir / "DOWNLOAD_GUIDE.md"

        guide_content = """# 预训练数据集下载指南

## 推荐方案（快速迭代 + 节省预算）

### 方案A: Kaggle数据集（推荐*****）
**优点**: 直接下载，质量高，规模适中
**步骤**:
1. 运行: `python download_pretrain_datasets.py --setup-kaggle`
2. 搜索: `python download_pretrain_datasets.py --search-kaggle`
3. 下载: `python download_pretrain_datasets.py --download-kaggle <dataset-name>`

**推荐数据集**:
- `aryashah2k/highway-accident-detection-dataset` (~500视频)
- `swaptr/car-crash-dataset` (~1000视频)

### 方案B: DoTA数据集（学术标准）
**优点**: 学术界广泛使用，标注完整
**步骤**:
1. 运行: `python download_pretrain_datasets.py --download-dota`
2. 按照README说明下载视频
3. 建议采样1000个视频（避免过大）

### 方案C: YouTube精选（补充）
**优点**: 免费，可自定义
**步骤**:
1. 运行: `python download_pretrain_datasets.py --setup-youtube`
2. 编辑播放列表文件
3. 运行: `python download_pretrain_datasets.py --download-youtube --max-videos 200`

## 最终推荐配置

**总视频数: 1000-1500个**
- Kaggle数据集: 800个（主力）
- YouTube精选: 200个（补充多样性）

**预估总大小: 8-12 GB**
**GPU训练时间: 2-4小时（预训练）**

## 快速开始

```bash
# 1. 设置Kaggle API
python download_pretrain_datasets.py --setup-kaggle

# 2. 搜索并下载数据集
python download_pretrain_datasets.py --search-kaggle
python download_pretrain_datasets.py --download-kaggle <dataset-name>

# 3. 开始预训练
python analysis/few_shot/pretrain.py --data-dir datasets/pretrain/kaggle
```
"""

        with open(guide_file, 'w', encoding='utf-8') as f:
            f.write(guide_content)

        print(f"\n[OK] 下载指南已生成: {guide_file}")
        return guide_file


def main():
    import argparse

    parser = argparse.ArgumentParser(description='下载预训练数据集')
    parser.add_argument('--info', action='store_true', help='显示数据集信息')
    parser.add_argument('--setup-kaggle', action='store_true', help='设置Kaggle API')
    parser.add_argument('--search-kaggle', action='store_true', help='搜索Kaggle数据集')
    parser.add_argument('--download-kaggle', type=str, help='下载指定的Kaggle数据集')
    parser.add_argument('--download-dota', action='store_true', help='下载DoTA数据集')
    parser.add_argument('--setup-youtube', action='store_true', help='设置YouTube下载')
    parser.add_argument('--download-youtube', action='store_true', help='从YouTube下载')
    parser.add_argument('--max-videos', type=int, default=500, help='YouTube最大下载数')
    parser.add_argument('--generate-guide', action='store_true', help='生成下载指南')

    args = parser.parse_args()

    downloader = DatasetDownloader()

    if args.info:
        downloader.print_dataset_info()
    elif args.setup_kaggle:
        downloader.setup_kaggle_api()
    elif args.search_kaggle:
        downloader.search_kaggle_datasets()
    elif args.download_kaggle:
        downloader.download_kaggle_dataset(args.download_kaggle)
    elif args.download_dota:
        downloader.download_dota()
    elif args.setup_youtube:
        downloader.setup_youtube_dl()
        downloader.create_youtube_playlist()
    elif args.download_youtube:
        playlist_file = downloader.output_dir / "youtube_playlists.json"
        if playlist_file.exists():
            downloader.download_from_youtube(str(playlist_file), args.max_videos)
        else:
            print("[ERROR] 请先运行 --setup-youtube 创建播放列表文件")
    elif args.generate_guide:
        downloader.generate_download_guide()
    else:
        # 默认显示信息和生成指南
        downloader.print_dataset_info()
        downloader.generate_download_guide()


if __name__ == "__main__":
    main()
