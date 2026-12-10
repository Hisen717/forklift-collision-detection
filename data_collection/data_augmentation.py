#!/usr/bin/env python3
"""
数据增强工具 - 扩充训练数据集
"""
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import albumentations as A
import json
import random

class DataAugmentor:
    """数据增强器"""

    def __init__(self, input_dir: str, output_dir: str, augmentations_per_image: int = 3):
        """
        Args:
            input_dir: 输入图像目录
            output_dir: 输出目录
            augmentations_per_image: 每张图像生成的增强版本数
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.aug_per_image = augmentations_per_image

        self.augmented_dir = self.output_dir / 'processed' / 'augmented'
        self.augmented_dir.mkdir(parents=True, exist_ok=True)

        # 定义增强管道
        self.transform = A.Compose([
            # 几何变换
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=15,
                p=0.5
            ),

            # 颜色变换
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.7
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.5
            ),

            # 模糊和噪声
            A.OneOf([
                A.MotionBlur(blur_limit=5, p=1.0),
                A.GaussianBlur(blur_limit=5, p=1.0),
                A.MedianBlur(blur_limit=5, p=1.0),
            ], p=0.3),

            A.GaussNoise(var_limit=(10.0, 50.0), mean=0, p=0.3),

            # 光照变化
            A.RandomShadow(p=0.3),
            A.RandomFog(fog_coef_range=(0.1, 0.3), p=0.2),

            # 图像质量
            A.ImageCompression(quality_range=(75, 100), p=0.3),
        ])

        # 轻度增强（用于高质量图像）
        self.light_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
        ])

    def get_image_files(self) -> list:
        """获取所有图像文件"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []

        for ext in image_extensions:
            image_files.extend(self.input_dir.rglob(f'*{ext}'))

        return image_files

    def augment_image(self, image_path: Path, use_light: bool = False) -> int:
        """增强单张图像"""
        # 读取图像
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"无法读取图像: {image_path}")
            return 0

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 选择增强管道
        transform = self.light_transform if use_light else self.transform

        # 生成增强版本
        augmented_count = 0
        image_name = image_path.stem

        for i in range(self.aug_per_image):
            try:
                # 应用增强
                augmented = transform(image=image)['image']

                # 转回BGR
                augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)

                # 保存
                output_filename = f'{image_name}_aug_{i:02d}.jpg'
                output_path = self.augmented_dir / output_filename

                cv2.imwrite(str(output_path), augmented_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

                augmented_count += 1

            except Exception as e:
                print(f"增强失败 {image_path.name}: {e}")

        return augmented_count

    def run(self, use_light: bool = False):
        """执行增强流程"""
        print("=" * 60)
        print("数据增强工具")
        print("=" * 60)

        image_files = self.get_image_files()
        print(f"找到 {len(image_files)} 张图像")

        if not image_files:
            print("没有找到图像文件")
            return

        # 随机选择部分图像进行增强（避免数据集过大）
        if len(image_files) > 2000:
            print(f"图像过多，随机选择 2000 张进行增强")
            image_files = random.sample(image_files, 2000)

        total_augmented = 0

        for image_path in tqdm(image_files, desc="增强图像"):
            count = self.augment_image(image_path, use_light)
            total_augmented += count

        # 保存统计信息
        stats = {
            'original_images': len(image_files),
            'augmented_images': total_augmented,
            'augmentations_per_image': self.aug_per_image,
            'use_light_augmentation': use_light,
        }

        stats_path = self.output_dir / 'processed' / 'augmentation_stats.json'
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)

        print("\n" + "=" * 60)
        print(f"增强完成！生成 {total_augmented} 张增强图像")
        print(f"统计信息保存至: {stats_path}")
        print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='数据增强')
    parser.add_argument('--input', type=str, required=True,
                        help='输入图像目录')
    parser.add_argument('--output', type=str, default='../datasets',
                        help='输出目录')
    parser.add_argument('--aug-per-image', type=int, default=3,
                        help='每张图像生成的增强版本数')
    parser.add_argument('--light', action='store_true',
                        help='使用轻度增强')

    args = parser.parse_args()

    augmentor = DataAugmentor(args.input, args.output, args.aug_per_image)
    augmentor.run(use_light=args.light)
