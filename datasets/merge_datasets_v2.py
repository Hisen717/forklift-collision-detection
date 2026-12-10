#!/usr/bin/env python3
"""
改进的数据集合并方案 - 包含person类别
"""
import os
import shutil
from pathlib import Path
import yaml

def merge_datasets_v2(source_datasets, output_dir):
    """
    合并多个YOLO格式数据集，支持多类别映射
    """
    output_dir = Path(output_dir)

    # 创建输出目录结构
    for split in ['train', 'val']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

    # 统计信息
    stats = {
        'train': {'images': 0, 'labels': 0, 'person': 0, 'vehicle': 0},
        'val': {'images': 0, 'labels': 0, 'person': 0, 'vehicle': 0}
    }

    # 合并每个数据集
    for dataset in source_datasets:
        source_path = Path(dataset['path'])
        class_mapping = dataset['class_mapping']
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
                # 生成唯一文件名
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
                                new_class_id = class_mapping.get(old_class_id, None)

                                if new_class_id is not None:
                                    parts[0] = str(new_class_id)
                                    f.write(' '.join(parts) + '\n')

                                    # 统计类别
                                    if new_class_id == 0:
                                        stats[split_dst]['person'] += 1
                                    elif new_class_id == 1:
                                        stats[split_dst]['vehicle'] += 1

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
    print(f"训练集:")
    print(f"  图像: {stats['train']['images']}")
    print(f"  标签: {stats['train']['labels']}")
    print(f"  person目标: {stats['train']['person']}")
    print(f"  vehicle目标: {stats['train']['vehicle']}")
    print(f"\n验证集:")
    print(f"  图像: {stats['val']['images']}")
    print(f"  标签: {stats['val']['labels']}")
    print(f"  person目标: {stats['val']['person']}")
    print(f"  vehicle目标: {stats['val']['vehicle']}")
    print(f"\n总计: {stats['train']['images'] + stats['val']['images']} 张图像")
    print(f"person目标总数: {stats['train']['person'] + stats['val']['person']}")
    print(f"vehicle目标总数: {stats['train']['vehicle'] + stats['val']['vehicle']}")
    print(f"\n数据集配置文件: {output_dir / 'data.yaml'}")

    return stats

if __name__ == '__main__':
    # 定义要合并的数据集（改进版）
    datasets = [
        {
            'name': 'forklift-v8',
            'path': 'roboflow/forklift-v8',
            'class_mapping': {0: 1}  # forklift -> vehicle
        },
        {
            'name': 'warehouse-v2',
            'path': 'roboflow/warehouse-v2',
            'class_mapping': {
                0: 1,  # Box -> vehicle
                1: 1,  # Car -> vehicle
                2: 0   # Human -> person ⭐
            }
        },
        {
            'name': 'warehouse-v3',
            'path': 'roboflow/warehouse-v3',
            'class_mapping': {0: 1}  # Boxes -> vehicle
        }
    ]

    # 输出目录
    output_dir = 'merged_v2'

    print("叉车碰撞检测数据集合并工具 v2")
    print("="*60)
    print(f"输出目录: {output_dir}")
    print(f"目标类别: 0=person, 1=vehicle")
    print(f"数据集数量: {len(datasets)}")

    # 执行合并
    stats = merge_datasets_v2(datasets, output_dir)

    print("\n✅ 数据集准备完成！")
    print("\n下一步:")
    print("1. 检查数据集: cd datasets/merged_v2")
    print("2. 开始云训练: cd ../cloud_training")
    print("3. 不需要运行自动标注（已包含person类别）")
