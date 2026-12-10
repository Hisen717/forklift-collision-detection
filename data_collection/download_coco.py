#!/usr/bin/env python3
"""
COCO数据集下载器 - 专注于叉车、人员、车辆相关类别
"""
import os
import json
import requests
from pathlib import Path
from tqdm import tqdm
from pycocotools.coco import COCO
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

class COCODownloader:
    """COCO数据集下载器"""

    # 相关类别ID（COCO 2017）
    TARGET_CATEGORIES = {
        1: 'person',           # 人员
        2: 'bicycle',          # 自行车
        3: 'car',              # 汽车
        4: 'motorcycle',       # 摩托车
        6: 'bus',              # 公交车
        8: 'truck',            # 卡车
        # 注意：COCO没有叉车类别，但truck可以作为相似物体
    }

    # 官方API（直接下载图像，无需完整数据集）
    COCO_ANNOTATION_URL = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'

    def __init__(self, output_dir: str, max_images: int = 2000, num_workers: int = 8):
        self.output_dir = Path(output_dir)
        self.max_images = max_images
        self.num_workers = num_workers
        self.raw_dir = self.output_dir / 'raw' / 'coco'
        self.processed_dir = self.output_dir / 'processed' / 'coco'

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def download_file(self, url: str, dest_path: Path) -> bool:
        """下载文件（带进度条和断点续传）"""
        try:
            # 检查是否已部分下载
            resume_header = {}
            if dest_path.exists():
                downloaded_size = dest_path.stat().st_size
                resume_header = {'Range': f'bytes={downloaded_size}-'}
                print(f"检测到已下载 {downloaded_size/1024/1024:.1f}MB，继续下载...")

            response = requests.get(url, stream=True, headers=resume_header, timeout=30)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            mode = 'ab' if resume_header else 'wb'

            with open(dest_path, mode) as f, tqdm(
                total=total_size,
                initial=dest_path.stat().st_size if resume_header else 0,
                unit='B',
                unit_scale=True,
                unit_divisor=1024
            ) as pbar:
                for chunk in response.iter_content(chunk_size=1024*1024):  # 1MB chunks
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

            print(f"✓ 下载成功")
            return True

        except Exception as e:
            print(f"✗ 下载失败: {e}")
            return False

    def download_annotations(self):
        """下载标注文件"""
        ann_zip = self.raw_dir / 'annotations.zip'

        if not ann_zip.exists():
            print("下载COCO标注文件...")
            print("提示：标注文件约241MB，从官方源下载可能较慢，请耐心等待...")
            self.download_file(self.COCO_ANNOTATION_URL, ann_zip)

            # 解压
            print("解压标注文件...")
            shutil.unpack_archive(ann_zip, self.raw_dir)
        else:
            print("标注文件已存在")

    def filter_and_download_images(self, split: str = 'train2017'):
        """筛选并下载相关图像"""
        ann_file = self.raw_dir / 'annotations' / f'instances_{split}.json'

        if not ann_file.exists():
            print(f"标注文件不存在: {ann_file}")
            return

        print(f"加载COCO标注: {split}")
        coco = COCO(str(ann_file))

        # 获取目标类别的所有图像ID
        target_cat_ids = list(self.TARGET_CATEGORIES.keys())
        img_ids = set()

        for cat_id in target_cat_ids:
            cat_img_ids = coco.getImgIds(catIds=[cat_id])
            img_ids.update(cat_img_ids)
            print(f"类别 {self.TARGET_CATEGORIES[cat_id]}: {len(cat_img_ids)} 张图像")

        img_ids = list(img_ids)[:self.max_images]
        print(f"总共筛选出 {len(img_ids)} 张图像")

        # 下载图像（多线程）
        output_img_dir = self.processed_dir / 'images' / split
        output_img_dir.mkdir(parents=True, exist_ok=True)

        downloaded = self._download_images_parallel(coco, img_ids, output_img_dir, split)
        print(f"成功下载 {downloaded}/{len(img_ids)} 张图像")

        # 保存筛选后的标注
        self.save_filtered_annotations(coco, img_ids, split)

    def _check_network_speed(self):
        """检测网络速度并警告用户"""
        print("\n检测网络速度...")
        test_url = 'http://images.cocodataset.org/train2017/000000000009.jpg'

        try:
            start = time.time()
            response = requests.get(test_url, timeout=15)
            elapsed = time.time() - start
            size_kb = len(response.content) / 1024
            speed_kbps = size_kb / elapsed

            print(f"网络速度: {speed_kbps:.1f} KB/s")

            # 估算下载时间
            estimated_time_hours = (self.max_images * 219 / speed_kbps) / 3600

            if speed_kbps < 50:
                print(f"⚠️  警告: 网络速度较慢 ({speed_kbps:.1f} KB/s)")
                print(f"⚠️  预计下载 {self.max_images} 张图像需要: {estimated_time_hours:.1f} 小时")
                print(f"⚠️  建议: 使用代理/VPN或减少 --max-images 参数")
            else:
                print(f"✓ 网络速度良好，预计下载时间: {estimated_time_hours:.1f} 小时")

        except Exception as e:
            print(f"⚠️  网络速度检测失败: {e}")
            print("继续下载...")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((requests.RequestException, IOError))
    )
    def _download_single_image(self, coco: COCO, img_id: int, output_dir: Path) -> bool:
        """下载单张图像"""
        try:
            img_info = coco.loadImgs(img_id)[0]
            img_url = img_info['coco_url']
            img_filename = img_info['file_name']
            img_path = output_dir / img_filename

            if img_path.exists():
                return True

            response = requests.get(img_url, timeout=15)
            response.raise_for_status()

            with open(img_path, 'wb') as f:
                f.write(response.content)

            return True
        except Exception as e:
            return False

    def _download_images_parallel(self, coco: COCO, img_ids: list, output_dir: Path, split: str) -> int:
        """并行下载图像"""
        print(f"使用 {self.num_workers} 个线程并行下载...")

        downloaded = 0
        failed = 0

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(self._download_single_image, coco, img_id, output_dir): img_id
                for img_id in img_ids
            }

            with tqdm(total=len(img_ids), desc=f"下载{split}图像") as pbar:
                for future in as_completed(futures):
                    if future.result():
                        downloaded += 1
                    else:
                        failed += 1
                    pbar.update(1)

        if failed > 0:
            print(f"警告: {failed} 张图像下载失败")

        return downloaded

    def save_filtered_annotations(self, coco: COCO, img_ids: list, split: str):
        """保存筛选后的标注"""
        output_ann_dir = self.processed_dir / 'annotations'
        output_ann_dir.mkdir(parents=True, exist_ok=True)

        # 构建新的标注文件
        new_annotations = {
            'images': [],
            'annotations': [],
            'categories': []
        }

        # 添加类别信息
        for cat_id, cat_name in self.TARGET_CATEGORIES.items():
            cat_info = coco.loadCats(cat_id)[0]
            new_annotations['categories'].append(cat_info)

        # 添加图像和标注
        for img_id in img_ids:
            img_info = coco.loadImgs(img_id)[0]
            new_annotations['images'].append(img_info)

            ann_ids = coco.getAnnIds(imgIds=img_id, catIds=list(self.TARGET_CATEGORIES.keys()))
            anns = coco.loadAnns(ann_ids)
            new_annotations['annotations'].extend(anns)

        # 保存
        output_file = output_ann_dir / f'filtered_{split}.json'
        with open(output_file, 'w') as f:
            json.dump(new_annotations, f)

        print(f"保存筛选后的标注: {output_file}")
        print(f"  图像数: {len(new_annotations['images'])}")
        print(f"  标注数: {len(new_annotations['annotations'])}")

    def run(self):
        """执行下载流程"""
        print("=" * 60)
        print("COCO数据集下载器")
        print("=" * 60)

        # 0. 网络速度检测
        self._check_network_speed()

        # 1. 下载标注
        self.download_annotations()

        # 2. 筛选并下载训练集图像
        print("\n处理训练集...")
        self.filter_and_download_images('train2017')

        # 3. 筛选并下载验证集图像
        print("\n处理验证集...")
        self.filter_and_download_images('val2017')

        print("\n" + "=" * 60)
        print("COCO数据集下载完成！")
        print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='下载COCO数据集相关类别')
    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--max-images', type=int, default=2000,
                        help='每个split最大图像数')
    parser.add_argument('--workers', type=int, default=8,
                        help='并行下载线程数')

    args = parser.parse_args()

    downloader = COCODownloader(args.output, args.max_images, args.workers)
    downloader.run()
