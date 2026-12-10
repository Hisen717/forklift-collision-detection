"""
YOLO自动标注模块
使用预训练YOLOv8模型自动标注图像
"""
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import yaml
import time


class YOLOAutoLabeler:
    def __init__(self, model_path='yolov8x.pt', conf_threshold=0.7):
        """
        初始化YOLO自动标注器

        Args:
            model_path: YOLO模型路径，默认使用YOLOv8x预训练模型
            conf_threshold: 置信度阈值
        """
        self.conf_threshold = conf_threshold

        # 添加重试机制加载模型
        max_retries = 3
        for attempt in range(max_retries):
            try:
                print(f"加载模型: {model_path} (尝试 {attempt+1}/{max_retries})")
                self.model = YOLO(model_path)
                print(f"✓ 模型加载成功")
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"模型加载失败（已重试{max_retries}次）: {e}")
                print(f"⚠ 模型下载失败，5秒后重试...")
                time.sleep(5)

        # COCO数据集中与叉车场景相关的类别
        self.target_classes = {
            0: 'person',
            2: 'car',
            5: 'bus',
            7: 'truck',
            # 注意：COCO没有forklift类别，需要将truck作为替代
        }

    def detect_and_label(self, image_path, output_label_path):
        """
        检测图像并生成YOLO格式标注

        Args:
            image_path: 输入图像路径
            output_label_path: 输出标注文件路径

        Returns:
            检测到的目标数量
        """
        # 读取图像
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"无法读取图像: {image_path}")
            return 0

        h, w = img.shape[:2]

        # 执行检测，添加GPU OOM自动降级
        try:
            results = self.model(img, conf=self.conf_threshold, verbose=False)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                print(f"⚠ GPU内存不足，自动切换到CPU模式")
                try:
                    import torch
                    torch.cuda.empty_cache()
                    # 强制使用CPU
                    results = self.model(img, conf=self.conf_threshold, verbose=False, device='cpu')
                except Exception as cpu_error:
                    print(f"CPU模式也失败: {cpu_error}")
                    return 0
            else:
                raise

        # 提取检测结果
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                # 只保留目标类别
                if cls_id in self.target_classes:
                    # 获取边界框坐标 (xyxy格式)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                    # 转换为YOLO格式 (归一化的中心点坐标和宽高)
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    width = (x2 - x1) / w
                    height = (y2 - y1) / h

                    # 映射类别ID（简化为：0=person, 1=vehicle）
                    label_cls = 0 if cls_id == 0 else 1

                    detections.append(f"{label_cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

        # 保存标注文件
        os.makedirs(os.path.dirname(output_label_path), exist_ok=True)
        with open(output_label_path, 'w') as f:
            f.write('\n'.join(detections))

        return len(detections)

    def batch_label(self, image_dir, output_dir, image_extensions=['.jpg', '.jpeg', '.png']):
        """
        批量标注图像

        Args:
            image_dir: 图像目录
            output_dir: 输出标注目录
            image_extensions: 支持的图像格式

        Returns:
            标注统计信息
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 获取所有图像文件
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(image_dir.glob(f'*{ext}')))
            image_files.extend(list(image_dir.glob(f'*{ext.upper()}')))

        print(f"找到 {len(image_files)} 张图像")

        stats = {
            'total_images': len(image_files),
            'labeled_images': 0,
            'total_detections': 0,
            'failed_images': []
        }

        # 批量处理
        for idx, img_path in enumerate(tqdm(image_files, desc="自动标注进度")):
            try:
                label_path = output_dir / f"{img_path.stem}.txt"
                num_detections = self.detect_and_label(img_path, label_path)

                if num_detections > 0:
                    stats['labeled_images'] += 1
                    stats['total_detections'] += num_detections
                else:
                    # 创建空标注文件
                    label_path.touch()

                # 定期清理GPU显存（每100张图像）
                if idx % 100 == 0 and idx > 0:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except ImportError:
                        pass

            except Exception as e:
                print(f"处理失败 {img_path}: {e}")
                stats['failed_images'].append(str(img_path))

        return stats


def main():
    """主函数：演示自动标注流程"""
    import argparse

    parser = argparse.ArgumentParser(description='YOLO自动标注工具')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出标注目录')
    parser.add_argument('--model', type=str, default='yolov8x.pt', help='YOLO模型路径')
    parser.add_argument('--conf', type=float, default=0.7, help='置信度阈值')

    args = parser.parse_args()

    # 创建标注器
    labeler = YOLOAutoLabeler(model_path=args.model, conf_threshold=args.conf)

    # 批量标注
    stats = labeler.batch_label(args.image_dir, args.output_dir)

    # 打印统计信息
    print("\n=== 标注统计 ===")
    print(f"总图像数: {stats['total_images']}")
    print(f"成功标注: {stats['labeled_images']}")
    print(f"总检测数: {stats['total_detections']}")
    print(f"平均每张: {stats['total_detections']/max(stats['labeled_images'], 1):.2f}")

    if stats['failed_images']:
        print(f"\n失败图像数: {len(stats['failed_images'])}")


if __name__ == '__main__':
    main()
