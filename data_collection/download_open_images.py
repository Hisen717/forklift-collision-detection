#!/usr/bin/env python3
"""
Open Images数据集下载器 - 工业场景和叉车相关图像
"""
import os
import csv
import requests
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

class OpenImagesDownloader:
    """Open Images数据集下载器"""

    # 目标类别（Open Images类别ID）
    TARGET_CLASSES = {
        '/m/01g317': 'Person',
        '/m/0k4j': 'Car',
        '/m/07r04': 'Truck',
        '/m/0199g': 'Bicycle',
        '/m/04_sv': 'Motorcycle',
        '/m/01bjv': 'Bus',
        '/m/0h2r6': 'Van',
        '/m/01prls': 'Forklift',  # 叉车！
        '/m/0h8lkj8': 'Warehouse',  # 仓库
    }

    BASE_URL = 'https://storage.googleapis.com/openimages/v6'

    def __init__(self, output_dir: str, max_images: int = 1500, num_workers: int = 8):
        self.output_dir = Path(output_dir)
        self.max_images = max_images
        self.num_workers = num_workers

        self.raw_dir = self.output_dir / 'raw' / 'open_images'
        self.processed_dir = self.output_dir / 'processed' / 'open_images'

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def download_metadata(self, split: str = 'train'):
        """下载元数据文件"""
        metadata_files = {
            'annotations': f'{split}-annotations-bbox.csv',
            'image_ids': f'{split}-images-boxable-with-rotation.csv',
        }

        for name, filename in metadata_files.items():
            local_path = self.raw_dir / filename

            if local_path.exists():
                print(f"{filename} 已存在")
                continue

            url = f'{self.BASE_URL}/{filename}'
            print(f"下载元数据: {filename}")

            try:
                response = requests.get(url, stream=True)
                response.raise_for_status()

                with open(local_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)

                print(f"下载完成: {filename}")
            except Exception as e:
                print(f"下载失败 {filename}: {e}")

    def filter_images(self, split: str = 'train'):
        """筛选包含目标类别的图像"""
        ann_file = self.raw_dir / f'{split}-annotations-bbox.csv'

        if not ann_file.exists():
            print(f"标注文件不存在: {ann_file}")
            return []

        print(f"加载标注文件: {ann_file}")
        df = pd.read_csv(ann_file)

        # 筛选目标类别
        target_class_ids = list(self.TARGET_CLASSES.keys())
        filtered_df = df[df['LabelName'].isin(target_class_ids)]

        # 获取唯一图像ID
        image_ids = filtered_df['ImageID'].unique()

        print(f"筛选出 {len(image_ids)} 张包含目标类别的图像")

        # 限制数量
        if len(image_ids) > self.max_images:
            image_ids = image_ids[:self.max_images]
            print(f"限制为 {self.max_images} 张")

        # 保存筛选后的标注
        output_ann_file = self.processed_dir / f'{split}_annotations.csv'
        filtered_df[filtered_df['ImageID'].isin(image_ids)].to_csv(
            output_ann_file, index=False
        )
        print(f"保存筛选后的标注: {output_ann_file}")

        return image_ids.tolist()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((requests.RequestException, IOError))
    )
    def download_image(self, image_id: str, split: str) -> bool:
        """下载单张图像"""
        output_dir = self.processed_dir / 'images' / split
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f'{image_id}.jpg'

        if output_path.exists():
            return True

        # Open Images图像URL格式
        url = f'https://storage.googleapis.com/openimages/v6/{split}/{image_id}.jpg'

        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()

            with open(output_path, 'wb') as f:
                f.write(response.content)

            return True
        except Exception as e:
            # 尝试备用URL
            try:
                url_alt = f'https://storage.googleapis.com/openimages/{split}/{image_id}.jpg'
                response = requests.get(url_alt, timeout=15)
                response.raise_for_status()

                with open(output_path, 'wb') as f:
                    f.write(response.content)

                return True
            except:
                return False

    def download_images_parallel(self, image_ids: list, split: str):
        """并行下载图像"""
        print(f"开始下载 {len(image_ids)} 张图像 (使用 {self.num_workers} 个线程)")

        downloaded = 0
        failed = 0

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(self.download_image, img_id, split): img_id
                for img_id in image_ids
            }

            with tqdm(total=len(image_ids), desc=f"下载{split}图像") as pbar:
                for future in as_completed(futures):
                    if future.result():
                        downloaded += 1
                    else:
                        failed += 1
                    pbar.update(1)

        print(f"下载完成: {downloaded} 成功, {failed} 失败")

    def run(self, splits: list = ['train', 'validation']):
        """执行下载流程"""
        print("=" * 60)
        print("Open Images数据集下载器")
        print("=" * 60)

        for split in splits:
            print(f"\n处理 {split} 集...")

            # 1. 下载元数据
            self.download_metadata(split)

            # 2. 筛选图像
            image_ids = self.filter_images(split)

            if not image_ids:
                print(f"没有找到 {split} 集的图像")
                continue

            # 3. 下载图像
            self.download_images_parallel(image_ids, split)

        print("\n" + "=" * 60)
        print("Open Images数据集下载完成！")
        print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='下载Open Images数据集')
    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--max-images', type=int, default=1500,
                        help='每个split最大图像数')
    parser.add_argument('--workers', type=int, default=8,
                        help='并行下载线程数')

    args = parser.parse_args()

    downloader = OpenImagesDownloader(
        args.output,
        max_images=args.max_images,
        num_workers=args.workers
    )
    downloader.run()
