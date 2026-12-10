"""
碰撞场景自动标注模块
基于规则的碰撞检测和严重程度评估
"""
import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json


class CollisionLabeler:
    def __init__(self, distance_threshold=50, danger_zone_ratio=0.3):
        """
        初始化碰撞标注器

        Args:
            distance_threshold: 碰撞距离阈值（像素）
            danger_zone_ratio: 危险区域比例（相对于图像尺寸）
        """
        self.distance_threshold = distance_threshold
        self.danger_zone_ratio = danger_zone_ratio

    def parse_yolo_label(self, label_path, img_width, img_height):
        """
        解析YOLO格式标注文件

        Args:
            label_path: 标注文件路径
            img_width: 图像宽度
            img_height: 图像高度

        Returns:
            检测目标列表
        """
        if not os.path.exists(label_path):
            return []

        objects = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_center = float(parts[1]) * img_width
                    y_center = float(parts[2]) * img_height
                    width = float(parts[3]) * img_width
                    height = float(parts[4]) * img_height

                    # 计算边界框
                    x1 = x_center - width / 2
                    y1 = y_center - height / 2
                    x2 = x_center + width / 2
                    y2 = y_center + height / 2

                    objects.append({
                        'class': cls_id,
                        'class_name': 'person' if cls_id == 0 else 'vehicle',
                        'center': (x_center, y_center),
                        'box': (x1, y1, x2, y2),
                        'width': width,
                        'height': height
                    })

        return objects

    def calculate_distance(self, obj1, obj2):
        """
        计算两个目标之间的距离

        Args:
            obj1, obj2: 目标对象

        Returns:
            中心点距离和边缘距离
        """
        # 中心点距离
        center_dist = np.sqrt(
            (obj1['center'][0] - obj2['center'][0]) ** 2 +
            (obj1['center'][1] - obj2['center'][1]) ** 2
        )

        # 边缘距离（考虑边界框）
        x1_1, y1_1, x2_1, y2_1 = obj1['box']
        x1_2, y1_2, x2_2, y2_2 = obj2['box']

        # 计算最近边缘距离
        dx = max(0, max(x1_1 - x2_2, x1_2 - x2_1))
        dy = max(0, max(y1_1 - y2_2, y1_2 - y2_1))
        edge_dist = np.sqrt(dx ** 2 + dy ** 2)

        return center_dist, edge_dist

    def assess_collision_risk(self, obj1, obj2, img_width, img_height):
        """
        评估碰撞风险

        Args:
            obj1, obj2: 目标对象
            img_width, img_height: 图像尺寸

        Returns:
            风险等级和详细信息
        """
        center_dist, edge_dist = self.calculate_distance(obj1, obj2)

        # 归一化距离
        norm_dist = edge_dist / np.sqrt(img_width ** 2 + img_height ** 2)

        # 判断是否为人-车碰撞（高风险）
        is_person_vehicle = (
            (obj1['class'] == 0 and obj2['class'] == 1) or
            (obj1['class'] == 1 and obj2['class'] == 0)
        )

        # 风险评估
        risk_info = {
            'center_distance': center_dist,
            'edge_distance': edge_dist,
            'normalized_distance': norm_dist,
            'is_person_vehicle': is_person_vehicle,
            'risk_level': 'safe'
        }

        # 风险等级判断
        if edge_dist < self.distance_threshold * 0.5:
            risk_info['risk_level'] = 'critical'  # 极高风险
        elif edge_dist < self.distance_threshold:
            risk_info['risk_level'] = 'high'  # 高风险
        elif edge_dist < self.distance_threshold * 2:
            risk_info['risk_level'] = 'medium'  # 中等风险
        elif edge_dist < self.distance_threshold * 3:
            risk_info['risk_level'] = 'low'  # 低风险

        # 人-车碰撞提升风险等级
        if is_person_vehicle and risk_info['risk_level'] in ['medium', 'high']:
            risk_levels = ['safe', 'low', 'medium', 'high', 'critical']
            current_idx = risk_levels.index(risk_info['risk_level'])
            risk_info['risk_level'] = risk_levels[min(current_idx + 1, len(risk_levels) - 1)]

        return risk_info

    def label_collision_scene(self, image_path, label_path, output_json_path):
        """
        标注碰撞场景

        Args:
            image_path: 图像路径
            label_path: YOLO标注路径
            output_json_path: 输出JSON路径

        Returns:
            碰撞场景信息
        """
        # 读取图像尺寸
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        h, w = img.shape[:2]

        # 解析标注
        objects = self.parse_yolo_label(label_path, w, h)

        if len(objects) < 2:
            return None

        # 检测所有目标对之间的碰撞风险
        collision_pairs = []

        for i in range(len(objects)):
            for j in range(i + 1, len(objects)):
                risk_info = self.assess_collision_risk(objects[i], objects[j], w, h)

                if risk_info['risk_level'] != 'safe':
                    collision_pairs.append({
                        'object1': {
                            'class': objects[i]['class_name'],
                            'center': objects[i]['center'],
                            'box': objects[i]['box']
                        },
                        'object2': {
                            'class': objects[j]['class_name'],
                            'center': objects[j]['center'],
                            'box': objects[j]['box']
                        },
                        'risk_info': risk_info
                    })

        if not collision_pairs:
            return None

        # 场景整体风险评估
        max_risk = max(pair['risk_info']['risk_level'] for pair in collision_pairs)

        scene_info = {
            'image_path': str(image_path),
            'image_size': {'width': w, 'height': h},
            'num_objects': len(objects),
            'num_persons': sum(1 for obj in objects if obj['class'] == 0),
            'num_vehicles': sum(1 for obj in objects if obj['class'] == 1),
            'collision_pairs': collision_pairs,
            'scene_risk_level': max_risk,
            'has_collision': True
        }

        # 保存JSON
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(scene_info, f, indent=2, ensure_ascii=False)

        return scene_info

    def batch_label_collisions(self, image_dir, label_dir, output_dir):
        """
        批量标注碰撞场景

        Args:
            image_dir: 图像目录
            label_dir: YOLO标注目录
            output_dir: 输出JSON目录

        Returns:
            统计信息
        """
        image_dir = Path(image_dir)
        label_dir = Path(label_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 获取所有图像
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))

        stats = {
            'total_images': len(image_files),
            'collision_scenes': 0,
            'risk_distribution': {
                'low': 0,
                'medium': 0,
                'high': 0,
                'critical': 0
            },
            'person_vehicle_collisions': 0
        }

        for img_path in tqdm(image_files, desc="碰撞场景标注"):
            label_path = label_dir / f"{img_path.stem}.txt"
            output_json = output_dir / f"{img_path.stem}.json"

            try:
                scene_info = self.label_collision_scene(img_path, label_path, output_json)

                if scene_info:
                    stats['collision_scenes'] += 1
                    stats['risk_distribution'][scene_info['scene_risk_level']] += 1

                    # 统计人-车碰撞
                    for pair in scene_info['collision_pairs']:
                        if pair['risk_info']['is_person_vehicle']:
                            stats['person_vehicle_collisions'] += 1
                            break

            except Exception as e:
                print(f"处理失败 {img_path}: {e}")

        return stats


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='碰撞场景自动标注工具')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--label_dir', type=str, required=True, help='YOLO标注目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出JSON目录')
    parser.add_argument('--distance', type=float, default=50, help='碰撞距离阈值')

    args = parser.parse_args()

    labeler = CollisionLabeler(distance_threshold=args.distance)
    stats = labeler.batch_label_collisions(args.image_dir, args.label_dir, args.output_dir)

    print("\n=== 碰撞场景标注统计 ===")
    print(f"总图像数: {stats['total_images']}")
    print(f"碰撞场景: {stats['collision_scenes']}")
    print(f"人-车碰撞: {stats['person_vehicle_collisions']}")
    print("\n风险分布:")
    for level, count in stats['risk_distribution'].items():
        print(f"  {level}: {count}")


if __name__ == '__main__':
    main()
