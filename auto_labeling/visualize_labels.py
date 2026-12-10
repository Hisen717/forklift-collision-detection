"""
标注结果可视化工具
可视化自动标注结果，用于快速检查标注质量
"""
import os
import cv2
import numpy as np
from pathlib import Path
import argparse
import random


class LabelVisualizer:
    def __init__(self):
        """初始化可视化器"""
        self.colors = {
            0: (0, 255, 0),    # person - 绿色
            1: (0, 0, 255),    # vehicle - 红色
        }
        self.class_names = {
            0: 'person',
            1: 'vehicle'
        }

    def draw_bbox(self, img, label_path):
        """
        在图像上绘制边界框

        Args:
            img: 输入图像
            label_path: 标注文件路径

        Returns:
            绘制后的图像
        """
        if not os.path.exists(label_path):
            return img

        h, w = img.shape[:2]
        img_draw = img.copy()

        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_center = float(parts[1]) * w
                    y_center = float(parts[2]) * h
                    width = float(parts[3]) * w
                    height = float(parts[4]) * h

                    # 计算边界框坐标
                    x1 = int(x_center - width / 2)
                    y1 = int(y_center - height / 2)
                    x2 = int(x_center + width / 2)
                    y2 = int(y_center + height / 2)

                    # 绘制边界框
                    color = self.colors.get(cls_id, (255, 255, 255))
                    cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 2)

                    # 绘制类别标签
                    label = self.class_names.get(cls_id, f'class_{cls_id}')
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(img_draw, (x1, y1 - label_size[1] - 4),
                                (x1 + label_size[0], y1), color, -1)
                    cv2.putText(img_draw, label, (x1, y1 - 2),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return img_draw

    def visualize_dataset(self, image_dir, label_dir, output_dir, num_samples=20):
        """
        可视化数据集样本

        Args:
            image_dir: 图像目录
            label_dir: 标注目录
            output_dir: 输出目录
            num_samples: 可视化样本数量
        """
        image_dir = Path(image_dir)
        label_dir = Path(label_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 获取所有图像
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))

        # 随机采样
        if len(image_files) > num_samples:
            image_files = random.sample(image_files, num_samples)

        print(f"可视化 {len(image_files)} 个样本...")

        for img_path in image_files:
            # 读取图像
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # 绘制标注
            label_path = label_dir / f"{img_path.stem}.txt"
            img_draw = self.draw_bbox(img, label_path)

            # 保存结果
            output_path = output_dir / f"{img_path.stem}_labeled.jpg"
            cv2.imwrite(str(output_path), img_draw)

        print(f"✓ 可视化结果已保存到: {output_dir}")

    def create_grid_visualization(self, image_dir, label_dir, output_path, grid_size=(4, 5)):
        """
        创建网格可视化

        Args:
            image_dir: 图像目录
            label_dir: 标注目录
            output_path: 输出图像路径
            grid_size: 网格大小 (rows, cols)
        """
        image_dir = Path(image_  label_dir = Path(label_dir)

        rows, cols = grid_size
        num_samples = rows * cols

        # 获取图像
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        if len(image_files) > num_samples:
            image_files = random.sample(image_files, num_samples)

        # 创建网格
        cell_size = 300
        grid_img = np.zeros((rows * cell_size, cols * cell_size, 3), dtype=np.uint8)

        for idx, img_path in enumerate(image_files[:num_samples]):
            row = idx // cols
            col = idx % cols

            # 读取和绘制
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            label_path = label_dir / f"{img_path.stem}.txt"
            img_draw = self.draw_bbox(img, label_path)

            # 调整大小
            img_resized = cv2.resize(img_draw, (cell_size, cell_size))

            # 放入网格
            y1 = row * cell_size
            y2 = (row + 1) * cell_size
            x1 = col * cell_size
            x2 = (col + 1) * cell_size
            grid_img[y1:y2, x1:x2] = img_resized

        # 保存网格图像
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(str(output_path), grid_img)
        print(f"✓ 网格可视化已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='标注结果可视化工具')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--label_dir', type=str, required=True, help='标注目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--num_samples', type=int, default=20, help='可视化样本数量')
    parser.add_argument('--grid', action='store_true', help='创建网格可视化')

    args = parser.parse_args()

    visualizer = LabelVisualizer()

    # 单独可视化
    visualizer.visualize_dataset(
        args.image_dir,
        args.label_dir,
        args.output_dir,
        args.num_samples
    )

    # 网格可视化
    if args.grid:
        grid_output = Path(args.output_dir) / 'grid_visualization.jpg'
        visualizer.create_grid_visualization(
            args.image_dir,
            args.label_dir,
            grid_output
        )


if __name__ == '__main__':
    main()
