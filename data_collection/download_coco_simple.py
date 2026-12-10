#!/usr/bin/env python3
"""
简化版COCO下载器 - 避免依赖冲突
"""
import os
import json
import requests
import argparse
from pathlib import Path
from tqdm import tqdm
import zipfile
import shutil

class SimpleCOCODownloader:
    """简化版COCO下载器"""

    TARGET_CATEGORIES = {
        1: 'person',
        2: 'bicycle',
        3: 'car',
        4: 'motorcycle',
        6: 'bus',
        8: 'truck',
    }

    # 添加镜像URL支持
    ANNOTATION_URLS = [
        'http://images.cocodataset.org/annotations/annotations_trainval2017.zip',
        'https://mirrors.tuna.tsinghua.edu.cn/coco/annotations/annotations_trainval2017.zip',
        'https://mirrors.aliyun.com/coco/annotations/annotations_trainval2017.zip'
    ]

    def __init__(self, output_dir: str, max_images: int = 1500):
        self.output_dir = Path(output_dir)
        self.max_images = max_images
        self.raw_dir = self.output_dir / 'raw' / 'coco'
        self.processed_dir = self.output_dir / 'processed' / 'coco'

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # 下载速度监控
        self.min_speed_threshold = 50 * 1024  # 50 KB/s 最低速度阈值

    def download_file(self, url: str, dest_path: Path) -> bool:
        """下载文件（带断点续传和速度监控）"""
        import time

        try:
            # 检查是否已部分下载
            resume_pos = 0
            mode = 'wb'
            if dest_path.exists():
                resume_pos = dest_path.stat().st_size
                mode = 'ab'
                print(f"继续下载（已完成 {resume_pos/1024/1024:.1f}MB）...")

            headers = {}
            if resume_pos > 0:
                headers['Range'] = f'bytes={resume_pos}-'

            response = requests.get(url, stream=True, headers=headers, timeout=30)

            # 如果服务器不支持断点续传，重新下载
            if response.status_code == 416:  # Range Not Satisfiable
                print("文件已完整下载")
                return True
            elif response.status_code not in [200, 206]:
                response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            if resume_pos > 0 and response.status_code == 206:
                total_size += resume_pos

            # 速度监控变量
            start_time = time.time()
            downloaded_bytes = 0
            last_check_time = start_time
            last_check_bytes = 0

            with open(dest_path, mode) as f:
                with tqdm(total=total_size, initial=resume_pos, unit='B',
                         unit_scale=True, unit_divisor=1024) as pbar:
                    for chunk in response.iter_content(chunk_size=1024*1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                            downloaded_bytes += len(chunk)

                            # 每5秒检查一次速度
                            current_time = time.time()
                            if current_time - last_check_time >= 5:
                                speed = (downloaded_bytes - last_check_bytes) / (current_time - last_check_time)
                                if speed < self.min_speed_threshold:
                                    print(f"\n⚠ 警告: 下载速度过慢 ({speed/1024:.1f} KB/s < {self.min_speed_threshold/1024:.1f} KB/s)")
                                    print("建议: 1) 使用VPN 2) 手动下载 3) 使用镜像源")
                                last_check_time = current_time
                                last_check_bytes = downloaded_bytes

            # 计算平均速度
            elapsed_time = time.time() - start_time
            avg_speed = downloaded_bytes / elapsed_time if elapsed_time > 0 else 0
            print(f"✓ 下载完成 (平均速度: {avg_speed/1024:.1f} KB/s)")
            return True

        except Exception as e:
            print(f"✗ 下载失败: {e}")
            return False

    def download_annotations(self):
        """下载并解压标注文件（支持多镜像源）"""
        ann_zip = self.raw_dir / 'annotations.zip'
        ann_dir = self.raw_dir / 'annotations'

        # 检查是否已解压
        if ann_dir.exists() and (ann_dir / 'instances_train2017.json').exists():
            print("标注文件已存在")
            return True

        # 下载
        if not ann_zip.exists() or ann_zip.stat().st_size < 240 * 1024 * 1024:  # 小于240MB说明不完整
            print("下载COCO标注文件（约241MB）...")

            # 尝试多个镜像源
            success = False
            for idx, url in enumerate(self.ANNOTATION_URLS):
                print(f"\n尝试镜像源 {idx+1}/{len(self.ANNOTATION_URLS)}: {url}")
                if self.download_file(url, ann_zip):
                    success = True
                    break
                else:
                    print(f"镜像源 {idx+1} 失败，尝试下一个...")

            if not success:
                print("\n✗ 所有镜像源均失败")
                print("\n手动下载方案:")
                print("1. 访问: http://images.cocodataset.org/annotations/annotations_trainval2017.zip")
                print(f"2. 保存到: {ann_zip}")
                print("3. 重新运行此脚本")
                return False

        # 解压
        print("解压标注文件...")
        try:
            with zipfile.ZipFile(ann_zip, 'r') as zip_ref:
                zip_ref.extractall(self.raw_dir)
            print("✓ 解压完成")
            return True
        except Exception as e:
            print(f"✗ 解压失败: {e}")
            # 删除损坏的文件
            if ann_zip.exists():
                ann_zip.unlink()
            return False

    def filter_and_download_images(self, split: str = 'train2017'):
        """筛选并下载图像"""
        ann_file = self.raw_dir / 'annotations' / f'instances_{split}.json'

        if not ann_file.exists():
            print(f"标注文件不存在: {ann_file}")
            return False

        print(f"\n加载标注: {split}")
        with open(ann_file, 'r') as f:
            coco_data = json.load(f)

        # 构建图像ID到图像信息的映射
        images_dict = {img['id']: img for img in coco_data['images']}

        # 筛选包含目标类别的图像
        target_cat_ids = set(self.TARGET_CATEGORIES.keys())
        img_ids = set()

        for ann in coco_data['annotations']:
            if ann['category_id'] in target_cat_ids:
                img_ids.add(ann['image_id'])

        img_ids = list(img_ids)[:self.max_images]
        print(f"筛选出 {len(img_ids)} 张相关图像")

        # 下载图像
        output_img_dir = self.processed_dir / 'images' / split
        output_img_dir.mkdir(parents=True, exist_ok=True)

        downloaded = 0
        failed = 0

        for img_id in tqdm(img_ids, desc=f"下载{split}图像"):
            img_info = images_dict[img_id]
            img_url = img_info['coco_url']
            img_filename = img_info['file_name']
            img_path = output_img_dir / img_filename

            if img_path.exists():
                downloaded += 1
                continue

            try:
                response = requests.get(img_url, timeout=10)
                response.raise_for_status()

                with open(img_path, 'wb') as f:
                    f.write(response.content)

                downloaded += 1
            except Exception as e:
                failed += 1
                if failed <= 5:  # 只显示前5个错误
                    print(f"\n下载失败 {img_filename}: {e}")

        print(f"\n✓ 成功: {downloaded}/{len(img_ids)}, 失败: {failed}")

        # 保存筛选后的标注
        self.save_filtered_annotations(coco_data, img_ids, split)
        return True

    def save_filtered_annotations(self, coco_data: dict, img_ids: list, split: str):
        """保存筛选后的标注"""
        output_ann_dir = self.processed_dir / 'annotations'
        output_ann_dir.mkdir(parents=True, exist_ok=True)

        img_ids_set = set(img_ids)

        # 筛选图像
        filtered_images = [img for img in coco_data['images'] if img['id'] in img_ids_set]

        # 筛选标注
        target_cat_ids = set(self.TARGET_CATEGORIES.keys())
        filtered_annotations = [
            ann for ann in coco_data['annotations']
            if ann['image_id'] in img_ids_set and ann['category_id'] in target_cat_ids
        ]

        # 筛选类别
        filtered_categories = [
            cat for cat in coco_data['categories']
            if cat['id'] in target_cat_ids
        ]

        new_data = {
            'images': filtered_images,
            'annotations': filtered_annotations,
            'categories': filtered_categories
        }

        output_file = output_ann_dir / f'filtered_{split}.json'
        with open(output_file, 'w') as f:
            json.dump(new_data, f)

        print(f"✓ 保存标注: {output_file}")
        print(f"  图像: {len(filtered_images)}, 标注: {len(filtered_annotations)}")

    def run(self):
        """执行下载流程"""
        print("=" * 60)
        print("COCO数据集下载器（简化版）")
        print("=" * 60)

        # 1. 下载标注
        if not self.download_annotations():
            print("\n✗ 标注文件下载失败")
            return False

        # 2. 下载训练集图像
        print("\n处理训练集...")
        self.filter_and_download_images('train2017')

        # 3. 下载验证集图像
        print("\n处理验证集...")
        self.filter_and_download_images('val2017')

        print("\n" + "=" * 60)
        print("COCO数据集下载完成！")
        print("=" * 60)
        return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='简化版COCO下载器')
    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--max-images', type=int, default=1500,
                        help='每个split最大图像数')

    args = parser.parse_args()

    downloader = SimpleCOCODownloader(args.output, args.max_images)
    success = downloader.run()

    import sys
    sys.exit(0 if success else 1)
