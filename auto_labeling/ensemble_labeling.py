"""
多模型集成标注模块
使用多个YOLO模型投票提高标注质量
"""
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
from collections import defaultdict
import time


class EnsembleLabeler:
    def __init__(self, model_paths=['yolov8x.pt', 'yolov8l.pt'], conf_threshold=0.6, iou_threshold=0.5):
        """
        初始化集成标注器

        Args:
            model_paths: 模型路径列表
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值，用于判断检测框是否一致
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # 添加重试机制加载模型
        self.models = []
        for model_path in model_paths:
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    print(f"加载模型: {model_path} (尝试 {attempt+1}/{max_retries})")
                    model = YOLO(model_path)
                    self.models.append(model)
                    print(f"✓ 模型加载成功")
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise RuntimeError(f"模型加载失败（已重试{max_retries}次）: {e}")
                    print(f"⚠ 模型下载失败，5秒后重试...")
                    time.sleep(5)

        # 目标类别映射
        self.target_classes = {0: 'person', 2: 'car', 5: 'bus', 7: 'truck'}

    def calculate_iou(self, box1, box2):
        """
        计算两个边界框的IoU

        Args:
            box1, box2: [x1, y1, x2, y2] 格式的边界框

        Returns:
            IoU值
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        # 计算交集
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0

        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)

        # 计算并集
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def ensemble_detect(self, image_path):
        """
        使用多个模型进行集成检测

        Args:
            image_path: 图像路径

        Returns:
            投票后的检测结果列表
        """
        img = cv2.imread(str(image_path))
        if img is None:
            return []

        h, w = img.shape[:2]

        # 收集所有模型的检测结果
        all_detections = []

        for model in self.models:
            results = model(img, conf=self.conf_threshold, verbose=False)

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])

                    if cls_id in self.target_classes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        label_cls = 0 if cls_id == 0 else 1

                        all_detections.append({
                            'box': [x1, y1, x2, y2],
                            'class': label_cls,
                            'conf': conf
                        })

        # 投票机制：合并相似的检测框
        final_detections = []
        used = [False] * len(all_detections)

        for i, det1 in enumerate(all_detections):
            if used[i]:
                continue

            # 找到所有与det1相似的检测框
            cluster = [det1]
            used[i] = True

            for j, det2 in enumerate(all_detections):
                if i != j and not used[j] and det1['class'] == det2['class']:
                    iou = self.calculate_iou(det1['box'], det2['box'])
                    if iou >= self.iou_threshold:
                        cluster.append(det2)
                        used[j] = True

            # 如果至少有2个模型检测到，则保留
            if len(cluster) >= 2:
                # 平均边界框和置信度
                avg_box = np.mean([d['box'] for d in cluster], axis=0)
                avg_conf = np.mean([d['conf'] for d in cluster])

                # 转换为YOLO格式
                x_center = ((avg_box[0] + avg_box[2]) / 2) / w
                y_center = ((avg_box[1] + avg_box[3]) / 2) / h
                width = (avg_box[2] - avg_box[0]) / w
                height = (avg_box[3] - avg_box[1]) / h

                final_detections.append({
                    'class': det1['class'],
                    'x_center': x_center,
                    'y_center': y_center,
                    'width': width,
                    'height': height,
                    'conf': avg_conf,
                    'votes': len(cluster)
                })

        return final_detections

    def batch_label(self, image_dir, output_dir, image_extensions=['.jpg', '.jpeg', '.png']):
        """
        批量集成标注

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
            'high_confidence': 0,  # 多模型一致的检测
            'failed_images': []
        }

        for idx, img_path in enumerate(tqdm(image_files, desc="集成标注进度")):
            try:
                detections = self.ensemble_detect(img_path)

                # 保存标注
                label_path = output_dir / f"{img_path.stem}.txt"
                with open(label_path, 'w') as f:
                    for det in detections:
                        line = f"{det['class']} {det['x_center']:.6f} {det['y_center']:.6f} {det['width']:.6f} {det['height']:.6f}"
                        f.write(line + '\n')

                        if det['votes'] >= 2:
                            stats['high_confidence'] += 1

                if detections:
                    stats['labeled_images'] += 1
                    stats['total_detections'] += len(detections)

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
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='多模型集成标注工具')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出标注目录')
    parser.add_argument('--models', nargs='+', default=['yolov8x.pt', 'yolov8l.pt'], help='模型路径列表')
    parser.add_argument('--conf', type=float, default=0.6, help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.5, help='IoU阈值')

    args = parser.parse_args()

    labeler = EnsembleLabeler(
        model_paths=args.models,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )

    stats = labeler.batch_label(args.image_dir, args.output_dir)

    print("\n=== 集成标注统计 ===")
    print(f"总图像数: {stats['total_images']}")
    print(f"成功标注: {stats['labeled_images']}")
    print(f"总检测数: {stats['total_detections']}")
    print(f"高置信度: {stats['high_confidence']}")
    print(f"平均每张: {stats['total_detections']/max(stats['labeled_images'], 1):.2f}")


if __name__ == '__main__':
    main()
