#!/usr/bin/env python3
"""
合并多个Roboflow数据集为统一的叉车碰撞检测数据集
"""
import os
import shutil
from pathlib import Path
import yaml

def merge_datasets(source_datasets, output_dir):
    """
    合并多个YOLO格式数据集

    Args:
        source_datasets: list of dict with 'path' and 'class_mapping'
        output_dir: 输出目录
    """
    output_dir = Path(output_dir)

    # 创建输出目录结构
    for split in ['train', 'val']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

    # 统计信息
    stats = {
        'train': {'images': 0, 'labels': 0},
        'val': {'images': 0, 'labels': 0}
    }

    # 合并每个数据集
    for dataset in source_datasets:
        source_path = Path(dataset['path'])
        class_mapping = dataset['class_mapping']  # {原始类别ID: 新类别ID}
        dataset_name = dataset.get('name', source_path.name)

        print(f"\n处理数据集: {dataset_name}")
        print(f"  路径: {source_path}")
        print(f"  类别映射: {class_mapping}")

        # 处理训练集和验证集
        for split_src, split_dst in [('train', 'train'), ('valid', 'val')]:
            src_img_dir = source_path / split_src / 'images'
            src_lbl_dir = source_path / split_src / 'labels'

            if not src_img_dir.exists():
                print(f"  警告: {split_src} 目录不存在，跳过")
                continue

            dst_img_dir = output_dir / split_dst / 'images'
            dst_lbl_dir = output_dir / split_dst / 'labels'

            # 复制图像和标签
            image_files = list(src_img_dir.glob('*.jpg')) + list(src_img_dir.glob('*.png'))

            for img_file in image_files:
                # 生成唯一文件名（添加数据集前缀）
                new_name = f"{dataset_name}_{img_file.name}"

                # 复制图像
                shutil.copy2(img_file, dst_img_dir / new_name)
                stats[split_dst]['images'] += 1

                # 处理标签文件
                lbl_file = src_lbl_dir / f"{img_file.stem}.txt"
                if lbl_file.exists():
                    new_lbl_file = dst_lbl_dir / f"{Path(new_name).stem}.txt"

                    # 读取并转换类别ID
                    with open(lbl_file, 'r') as f:
                        lines = f.readlines()

                    with open(new_lbl_file, 'w') as f:
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                old_class_id = int(parts[0])
                                new_class_id = class_mapping.get(old_class_id, old_class_id)
                                parts[0] = str(new_class_id)
                                f.write(' '.join(parts) + '\n')

                    stats[split_dst]['labels'] += 1

            print(f"  {split_src} -> {split_dst}: {len(image_files)} 张图像")

    # 创建data.yaml
    data_yaml = {
        'path': str(output_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': 2,
        'names': ['person', 'vehicle']
    }

    with open(output_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    # 打印统计信息
    print("\n" + "="*60)
    print("合并完成！")
    print("="*60)
    print(f"训练集: {stats['train']['images']} 张图像, {stats['train']['labels']} 个标签文件")
    print(f"验证集: {stats['val']['images']} 张图像, {stats['val']['labels']} 个标签文件")
    print(f"总计: {stats['train']['images'] + stats['val']['images']} 张图像")
    print(f"\n数据集配置文件: {output_dir / 'data.yaml'}")
    print(f"数据集目录: {output_dir}")

    return stats

if __name__ == '__main__':
    # 定义要合并的数据集
    datasets = [
        {
            'name': 'forklift-v8',
            'path': 'roboflow/forklift-v8',
            'class_mapping': {0: 1}  # forklift -> vehicle (class 1)
        },
        {
            'name': 'warehouse-v3',
            'path': 'roboflow/warehouse-v3',
            'class_mapping': {0: 1}  # boxes -> vehicle (class 1)
        }
    ]

    # 输出目录
    output_dir = 'merged'

    print("叉车碰撞检测数据集合并工具")
    print("="*60)
    print(f"输出目录: {output_dir}")
    print(f"目标类别: 0=person, 1=vehicle")

    # 执行合并
    stats = merge_datasets(datasets, output_dir)

    print("\n下一步:")
    print("1. 检查合并后的数据集: cd datasets/merged")
    print("2. 运行自动标注添加person类别: cd ../auto_labeling")
    print("3. 开始训练: cd ../cloud_training")
