"""
数据预处理模块
图像预处理、数据集划分和YOLO格式转换
"""
import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
import yaml
from sklearn.model_selection import train_test_split
import random


class DataPreprocessor:
    def __init__(self, target_size=(640, 640), train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
        """
        初始化数据预处理器

        Args:
            target_size: 目标图像尺寸
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        """
        self.target_size = target_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为1"

    def resize_image(self, image_path, output_path, keep_aspect_ratio=True):
        """
        调整图像大小

        Args:
            image_path: 输入图像路径
            output_path: 输出图像路径
            keep_aspect_ratio: 是否保持宽高比

        Returns:
            缩放比例 (scale_x, scale_y)
        """
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        h, w = img.shape[:2]
        target_w, target_h = self.target_size

        if keep_aspect_ratio:
            # 保持宽高比，填充黑边
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # 创建黑色画布
            canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

            # 居中放置
            x_offset = (target_w - new_w) // 2
            y_offset = (target_h - new_h) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

            scale_x = scale
            scale_y = scale
            offset_x = x_offset / target_w
            offset_y = y_offset / target_h

        else:
            # 直接拉伸
            canvas = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            scale_x = target_w / w
            scale_y = target_h / h
            offset_x = 0
            offset_y = 0

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(str(output_path), canvas)

        return {
            'scale_x': scale_x,
            'scale_y': scale_y,
            'offset_x': offset_x,
            'offset_y': offset_y,
            'original_size': (w, h),
            'target_size': (target_w, target_h)
        }

    def adjust_label(self, label_path, output_path, transform_info):
        """
        根据图像变换调整标注

        Args:
            label_path: 输入标注路径
            output_path: 输出标注路径
            transform_info: 变换信息
        """
        if not os.path.exists(label_path):
            # 创建空标注文件
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).touch()
            return

        scale_x = transform_info['scale_x']
        scale_y = transform_info['scale_y']
        offset_x = transform_info['offset_x']
        offset_y = transform_info['offset_y']

        adjusted_lines = []

        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = parts[0]
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    # 调整坐标（考虑缩放和偏移）
                    new_x = x_center * scale_x + offset_x
                    new_y = y_center * scale_y + offset_y
                    new_w = width * scale_x
                    new_h = height * scale_y

                    # 确保在有效范围内
                    new_x = max(0, min(1, new_x))
                    new_y = max(0, min(1, new_y))
                    new_w = max(0, min(1, new_w))
                    new_h = max(0, min(1, new_h))

                    adjusted_lines.append(f"{cls_id} {new_x:.6f} {new_y:.6f} {new_w:.6f} {new_h:.6f}")

        # 保存调整后的标注
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write('\n'.join(adjusted_lines))

    def split_dataset(self, image_dir, label_dir, output_base_dir, seed=42):
        """
        划分数据集

        Args:
            image_dir: 图像目录
            label_dir: 标注目录
            output_base_dir: 输出基础目录
            seed: 随机种子

        Returns:
            划分统计信息
        """
        random.seed(seed)
        np.random.seed(seed)

        image_dir = Path(image_dir)
        label_dir = Path(label_dir)
        output_base_dir = Path(output_base_dir)

        # 获取所有图像文件
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        image_files = [f for f in image_files if (label_dir / f"{f.stem}.txt").exists()]

        print(f"找到 {len(image_files)} 对图像-标注对")

        # 划分数据集
        train_files, temp_files = train_test_split(
            image_files,
            train_size=self.train_ratio,
            random_state=seed
        )

        val_size = self.val_ratio / (self.val_ratio + self.test_ratio)
        val_files, test_files = train_test_split(
            temp_files,
            train_size=val_size,
            random_state=seed
        )

        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files
        }

        stats = {
            'total': len(image_files),
            'train': len(train_files),
            'val': len(val_files),
            'test': len(test_files)
        }

        # 复制文件到对应目录
        for split_name, files in splits.items():
            img_output_dir = output_base_dir / 'images' / split_name
            label_output_dir = output_base_dir / 'labels' / split_name

            img_output_dir.mkdir(parents=True, exist_ok=True)
            label_output_dir.mkdir(parents=True, exist_ok=True)

            failed_count = 0
            for img_file in tqdm(files, desc=f"处理 {split_name} 集"):
                try:
                    # 处理图像
                    output_img = img_output_dir / img_file.name
                    transform_info = self.resize_image(img_file, output_img)

                    if transform_info:
                        # 处理标注
                        label_file = label_dir / f"{img_file.stem}.txt"
                        output_label = label_output_dir / f"{img_file.stem}.txt"
                        self.adjust_label(label_file, output_label, transform_info)
                except Exception as e:
                    failed_count += 1
                    print(f"\n处理失败 {img_file.name}: {e}")
                    continue

            if failed_count > 0:
                print(f"\n{split_name} 集处理完成，失败 {failed_count} 个文件")

        return stats

    def create_data_yaml(self, output_base_dir, class_names=['person', 'vehicle']):
        """
        创建YOLO数据集配置文件

        Args:
            output_base_dir: 数据集基础目录
            class_names: 类别名称列表
        """
        output_base_dir = Path(output_base_dir)

        data_yaml = {
            'path': str(output_base_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(class_names),
            'names': class_names
        }

        yaml_path = output_base_dir / 'data.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)

        print(f"数据集配置已保存: {yaml_path}")

        return yaml_path

    def augment_data(self, image_path, label_path, output_dir, num_augmentations=3):
        """
        数据增强（可选）

        Args:
            image_path: 图像路径
            label_path: 标注路径
            output_dir: 输出目录
            num_augmentations: 增强数量
        """
        img = cv2.imread(str(image_path))
        if img is None:
            return

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 读取标注
        with open(label_path, 'r') as f:
            labels = f.readlines()

        base_name = Path(image_path).stem

        for i in range(num_augmentations):
            aug_img = img.copy()

            # 随机增强
            if random.random() > 0.5:
                # 水平翻转
                aug_img = cv2.flip(aug_img, 1)
                aug_labels = []
                for label in labels:
                    parts = label.strip().split()
                    if len(parts) >= 5:
                        cls_id = parts[0]
                        x_center = 1 - float(parts[1])  # 翻转x坐标
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        aug_labels.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            else:
                aug_labels = [l.strip() for l in labels]

            # 亮度调整
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                aug_img = np.clip(aug_img * factor, 0, 255).astype(np.uint8)

            # 保存增强后的数据
            aug_img_path = output_dir / f"{base_name}_aug{i}.jpg"
            aug_label_path = output_dir / f"{base_name}_aug{i}.txt"

            cv2.imwrite(str(aug_img_path), aug_img)
            with open(aug_label_path, 'w') as f:
                f.write('\n'.join(aug_labels))


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='数据预处理工具')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--label_dir', type=str, required=True, help='标注目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--size', type=int, default=640, help='目标图像尺寸')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='测试集比例')

    args = parser.parse_args()

    preprocessor = DataPreprocessor(
        target_size=(args.size, args.size),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )

    # 划分数据集
    stats = preprocessor.split_dataset(
        args.image_dir,
        args.label_dir,
        args.output_dir
    )

    print("\n=== 数据集划分统计 ===")
    print(f"总数据量: {stats['total']}")
    print(f"训练集: {stats['train']} ({stats['train']/stats['total']*100:.1f}%)")
    print(f"验证集: {stats['val']} ({stats['val']/stats['total']*100:.1f}%)")
    print(f"测试集: {stats['test']} ({stats['test']/stats['total']*100:.1f}%)")

    # 创建data.yaml
    preprocessor.create_data_yaml(args.output_dir)


if __name__ == '__main__':
    main()
