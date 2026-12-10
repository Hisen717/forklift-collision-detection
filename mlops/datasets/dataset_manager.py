"""
数据集管理工具 - 数据集版本控制和管理
"""
import os
import json
import hashlib
import shutil
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import yaml


class DatasetManager:
    """数据集管理器"""

    def __init__(self, datasets_root: str = "../datasets"):
        self.datasets_root = Path(datasets_root)
        self.datasets_root.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.datasets_root / "datasets_metadata.json"
        self.load_metadata()

    def load_metadata(self):
        """加载数据集元数据"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {'datasets': {}}

    def save_metadata(self):
        """保存数据集元数据"""
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)

    def create_dataset(self, name: str, source_path: str,
                      description: str = "", tags: List[str] = None) -> str:
        """创建新数据集版本"""
        dataset_id = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dataset_path = self.datasets_root / dataset_id

        # 复制数据
        shutil.copytree(source_path, dataset_path)

        # 计算数据集哈希
        dataset_hash = self._compute_dataset_hash(dataset_path)

        # 统计信息
        stats = self._compute_statistics(dataset_path)

        # 保存元数据
        self.metadata['datasets'][dataset_id] = {
            'name': name,
            'version': dataset_id,
            'description': description,
            'tags': tags or [],
            'created_at': datetime.now().isoformat(),
            'path': str(dataset_path),
            'hash': dataset_hash,
            'statistics': stats
        }

        self.save_metadata()
        print(f"数据集已创建: {dataset_id}")
        return dataset_id

    def _compute_dataset_hash(self, dataset_path: Path) -> str:
        """计算数据集哈希值"""
        hasher = hashlib.sha256()

        # 对所有文件进行哈希
        for file_path in sorted(dataset_path.rglob('*')):
            if file_path.is_file():
                with open(file_path, 'rb') as f:
                    hasher.update(f.read())

        return hasher.hexdigest()

    def _compute_statistics(self, dataset_path: Path) -> Dict:
        """计算数据集统计信息"""
        stats = {
            'total_images': 0,
            'total_labels': 0,
            'total_size_mb': 0,
            'class_distribution': {}
        }

        # 统计图像
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        images = [f for f in dataset_path.rglob('*')
                 if f.suffix.lower() in image_extensions]
        stats['total_images'] = len(images)

        # 统计标签
        label_files = list(dataset_path.rglob('*.txt'))
        stats['total_labels'] = len(label_files)

        # 统计类别分布
        class_counts = {}
        for label_file in label_files:
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        class_counts[class_id] = class_counts.get(class_id, 0) + 1

        stats['class_distribution'] = class_counts

        # 计算总大小
        total_size = sum(f.stat().st_size for f in dataset_path.rglob('*') if f.is_file())
        stats['total_size_mb'] = round(total_size / (1024 * 1024), 2)

        return stats

    def list_datasets(self, name_filter: Optional[str] = None) -> List[Dict]:
        """列出所有数据集"""
        datasets = []
        for dataset_id, metadata in self.metadata['datasets'].items():
            if name_filter and name_filter not in metadata['name']:
                continue
            datasets.append(metadata)

        return sorted(datasets, key=lambda x: x['created_at'], reverse=True)

    def get_dataset(self, dataset_id: str) -> Optional[Dict]:
        """获取数据集信息"""
        return self.metadata['datasets'].get(dataset_id)

    def delete_dataset(self, dataset_id: str):
        """删除数据集"""
        if dataset_id not in self.metadata['datasets']:
            print(f"错误: 数据集 {dataset_id} 不存在")
            return

        dataset_path = Path(self.metadata['datasets'][dataset_id]['path'])
        if dataset_path.exists():
            shutil.rmtree(dataset_path)

        del self.metadata['datasets'][dataset_id]
        self.save_metadata()
        print(f"数据集已删除: {dataset_id}")

    def merge_datasets(self, dataset_ids: List[str], new_name: str,
                      description: str = "") -> str:
        """合并多个数据集"""
        merged_path = self.datasets_root / f"temp_merge_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        merged_path.mkdir(parents=True, exist_ok=True)

        # 创建子目录
        (merged_path / 'images').mkdir(exist_ok=True)
        (merged_path / 'labels').mkdir(exist_ok=True)

        # 合并数据
        for dataset_id in dataset_ids:
            dataset = self.get_dataset(dataset_id)
            if not dataset:
                print(f"警告: 数据集 {dataset_id} 不存在，跳过")
                continue

            dataset_path = Path(dataset['path'])

            # 复制图像和标签
            for img_file in (dataset_path / 'images').rglob('*'):
                if img_file.is_file():
                    shutil.copy2(img_file, merged_path / 'images' / img_file.name)

            for label_file in (dataset_path / 'labels').rglob('*'):
                if label_file.is_file():
                    shutil.copy2(label_file, merged_path / 'labels' / label_file.name)

        # 创建新数据集
        new_dataset_id = self.create_dataset(
            new_name,
            str(merged_path),
            description=f"合并自: {', '.join(dataset_ids)}\n{description}",
            tags=['merged']
        )

        # 清理临时目录
        shutil.rmtree(merged_path)

        return new_dataset_id

    def split_dataset(self, dataset_id: str, train_ratio: float = 0.8,
                     val_ratio: float = 0.1) -> Dict[str, str]:
        """划分数据集为训练/验证/测试集"""
        import random

        dataset = self.get_dataset(dataset_id)
        if not dataset:
            print(f"错误: 数据集 {dataset_id} 不存在")
            return {}

        dataset_path = Path(dataset['path'])
        split_path = self.datasets_root / f"{dataset_id}_split"
        split_path.mkdir(parents=True, exist_ok=True)

        # 创建子目录
        for split in ['train', 'val', 'test']:
            (split_path / 'images' / split).mkdir(parents=True, exist_ok=True)
            (split_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

        # 获取所有图像文件
        image_files = list((dataset_path / 'images').rglob('*'))
        image_files = [f for f in image_files if f.is_file()]
        random.shuffle(image_files)

        # 计算分割点
        total = len(image_files)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        splits = {
            'train': image_files[:train_end],
            'val': image_files[train_end:val_end],
            'test': image_files[val_end:]
        }

        # 复制文件
        for split_name, files in splits.items():
            for img_file in files:
                # 复制图像
                shutil.copy2(img_file, split_path / 'images' / split_name / img_file.name)

                # 复制对应的标签
                label_file = dataset_path / 'labels' / img_file.with_suffix('.txt').name
                if label_file.exists():
                    shutil.copy2(label_file, split_path / 'labels' / split_name / label_file.name)

        # 创建dataset.yaml
        dataset_yaml = {
            'path': str(split_path.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': 5,
            'names': ['叉车', '人员', '障碍物', '货物', '碰撞区域']
        }

        with open(split_path / 'dataset.yaml', 'w', encoding='utf-8') as f:
            yaml.dump(dataset_yaml, f, allow_unicode=True)

        print(f"数据集已划分: train={len(splits['train'])}, "
              f"val={len(splits['val'])}, test={len(splits['test'])}")

        return {
            'train': str(split_path / 'images' / 'train'),
            'val': str(split_path / 'images' / 'val'),
            'test': str(split_path / 'images' / 'test')
        }

    def export_dataset(self, dataset_id: str, output_path: str, format: str = "yolo"):
        """导出数据集为指定格式"""
        dataset = self.get_dataset(dataset_id)
        if not dataset:
            print(f"错误: 数据集 {dataset_id} 不存在")
            return

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        if format == "yolo":
            # 复制整个数据集
            shutil.copytree(dataset['path'], output_path / dataset_id)
            print(f"数据集已导出到: {output_path / dataset_id}")

        elif format == "coco":
            # TODO: 实现COCO格式转换
            print("COCO格式导出尚未实现")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="数据集管理工具")
    parser.add_argument("--action", required=True,
                       choices=["create", "list", "delete", "merge", "split", "export"],
                       help="操作类型")
    parser.add_argument("--name", help="数据集名称")
    parser.add_argument("--source", help="源数据路径")
    parser.add_argument("--dataset-id", help="数据集ID")
    parser.add_argument("--dataset-ids", nargs='+', help="多个数据集ID（用于合并）")
    parser.add_argument("--description", default="", help="数据集描述")
    parser.add_argument("--output", help="输出路径")
    parser.add_argument("--format", default="yolo", choices=["yolo", "coco"],
                       help="导出格式")

    args = parser.parse_args()

    manager = DatasetManager()

    if args.action == "create":
        if not args.name or not args.source:
            print("错误: 创建数据集需要 --name 和 --source")
            return
        manager.create_dataset(args.name, args.source, args.description)

    elif args.action == "list":
        datasets = manager.list_datasets(args.name)
        for ds in datasets:
            print(f"{ds['version']}: {ds['name']} - {ds['statistics']['total_images']} 张图像")

    elif args.action == "delete":
        if not args.dataset_id:
            print("错误: 删除数据集需要 --dataset-id")
            return
        manager.delete_dataset(args.dataset_id)

    elif args.action == "merge":
        if not args.dataset_ids or not args.name:
            print("错误: 合并数据集需要 --dataset-ids 和 --name")
            return
        manager.merge_datasets(args.dataset_ids, args.name, args.description)

    elif args.action == "split":
        if not args.dataset_id:
            print("错误: 划分数据集需要 --dataset-id")
            return
        manager.split_dataset(args.dataset_id)

    elif args.action == "export":
        if not args.dataset_id or not args.output:
            print("错误: 导出数据集需要 --dataset-id 和 --output")
            return
        manager.export_dataset(args.dataset_id, args.output, args.format)


if __name__ == "__main__":
    main()
