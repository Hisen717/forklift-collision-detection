"""
标注数据导出工具 - 将Label Studio标注转换为训练格式
"""
import os
import json
import argparse
from pathlib import Path
from typing import List, Dict
import requests
from datetime import datetime
import yaml


class AnnotationExporter:
    def __init__(self, label_studio_url: str = "http://localhost:8080", api_key: str = None):
        self.url = label_studio_url
        self.api_key = api_key or os.getenv("LABEL_STUDIO_API_KEY")
        self.headers = {"Authorization": f"Token {self.api_key}"}

    def export_annotations(self, project_id: int, export_format: str = "YOLO") -> List[Dict]:
        """导出项目的所有标注"""
        response = requests.get(
            f"{self.url}/api/projects/{project_id}/export",
            headers=self.headers,
            params={"exportType": export_format}
        )
        response.raise_for_status()
        return response.json()

    def convert_to_yolo(self, annotations: List[Dict], output_dir: str,
                       class_mapping: Dict[str, int]):
        """转换为YOLO格式"""
        output_dir = Path(output_dir)
        images_dir = output_dir / "images"
        labels_dir = output_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        for ann in annotations:
            if not ann.get("annotations"):
                continue

            task_id = ann["id"]
            image_path = ann["data"].get("image") or ann["data"].get("video")

            # 处理每个标注
            yolo_labels = []
            for result in ann["annotations"][0]["result"]:
                if result["type"] == "rectanglelabels":
                    label = result["value"]["rectanglelabels"][0]
                    class_id = class_mapping.get(label, 0)

                    # 转换坐标 (百分比 -> YOLO格式)
                    x = result["value"]["x"] / 100
                    y = result["value"]["y"] / 100
                    w = result["value"]["width"] / 100
                    h = result["value"]["height"] / 100

                    # YOLO格式: class_id center_x center_y width height
                    center_x = x + w / 2
                    center_y = y + h / 2
                    yolo_labels.append(f"{class_id} {center_x} {center_y} {w} {h}")

            # 保存标注文件
            if yolo_labels:
                label_file = labels_dir / f"{task_id}.txt"
                with open(label_file, 'w') as f:
                    f.write('\n'.join(yolo_labels))

        print(f"导出完成: {len(annotations)} 个标注")

    def create_dataset_yaml(self, output_dir: str, class_names: List[str],
                          train_split: float = 0.8):
        """创建YOLO数据集配置文件"""
        output_dir = Path(output_dir)

        dataset_config = {
            "path": str(output_dir.absolute()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(class_names),
            "names": class_names
        }

        config_file = output_dir / "dataset.yaml"
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(dataset_config, f, allow_unicode=True)

        print(f"数据集配置已保存: {config_file}")

    def split_dataset(self, output_dir: str, train_ratio: float = 0.8,
                     val_ratio: float = 0.1):
        """划分训练集、验证集和测试集"""
        import shutil
        import random

        output_dir = Path(output_dir)
        images_dir = output_dir / "images"
        labels_dir = output_dir / "labels"

        # 创建子目录
        for split in ["train", "val", "test"]:
            (images_dir / split).mkdir(exist_ok=True)
            (labels_dir / split).mkdir(exist_ok=True)

        # 获取所有标注文件
        label_files = list(labels_dir.glob("*.txt"))
        random.shuffle(label_files)

        # 计算分割点
        total = len(label_files)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        splits = {
            "train": label_files[:train_end],
            "val": label_files[train_end:val_end],
            "test": label_files[val_end:]
        }

        # 移动文件
        for split, files in splits.items():
            for label_file in files:
                # 移动标注文件
                shutil.move(str(label_file), str(labels_dir / split / label_file.name))

                # 移动对应的图像文件（假设同名）
                image_file = images_dir / label_file.with_suffix('.jpg').name
                if image_file.exists():
                    shutil.move(str(image_file), str(images_dir / split / image_file.name))

        print(f"数据集划分完成: train={len(splits['train'])}, "
              f"val={len(splits['val'])}, test={len(splits['test'])}")


def main():
    parser = argparse.ArgumentParser(description="导出Label Studio标注")
    parser.add_argument("--project-id", type=int, required=True, help="项目ID")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--format", default="YOLO", choices=["YOLO", "COCO"],
                       help="导出格式")
    parser.add_argument("--split", action="store_true", help="划分数据集")
    parser.add_argument("--url", default="http://localhost:8080",
                       help="Label Studio URL")
    parser.add_argument("--api-key", help="API密钥")

    args = parser.parse_args()

    exporter = AnnotationExporter(args.url, args.api_key)

    # 导出标注
    annotations = exporter.export_annotations(args.project_id, args.format)

    # 类别映射
    class_mapping = {
        "叉车": 0,
        "人员": 1,
        "障碍物": 2,
        "货物": 3,
        "碰撞区域": 4
    }
    class_names = list(class_mapping.keys())

    # 转换格式
    if args.format == "YOLO":
        exporter.convert_to_yolo(annotations, args.output, class_mapping)
        exporter.create_dataset_yaml(args.output, class_names)

        if args.split:
            exporter.split_dataset(args.output)


if __name__ == "__main__":
    main()
