#!/usr/bin/env python3
"""
修复标注文件的类别ID映射问题
将原始ID映射到连续的0-11范围
"""
import os
from pathlib import Path
import shutil

# 原始ID到新ID的映射
# 原始ID: (新ID, 类别名)
ID_MAPPING = {
    1: (0, 'car'),
    2: (1, 'cardboard box'),
    4: (2, 'forklift'),
    5: (3, 'freight container'),
    7: (4, 'helmet'),
    10: (5, 'person'),
    12: (6, 'road sign'),
    13: (7, 'safety vest'),
    15: (8, 'traffic cone'),
    17: (9, 'truck'),
    18: (10, 'van'),
    19: (11, 'wood pallet')
}

def fix_label_file(label_path):
    """修复单个标注文件"""
    with open(label_path, 'r') as f:
        lines = f.readlines()

    fixed_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            old_id = int(parts[0])
            if old_id in ID_MAPPING:
                new_id = ID_MAPPING[old_id][0]
                parts[0] = str(new_id)
                fixed_lines.append(' '.join(parts) + '\n')

    with open(label_path, 'w') as f:
        f.writelines(fixed_lines)

def main():
    # 数据集路径
    dataset_path = Path(r'.\datasets\finaldataset')
    labels_dir = dataset_path / 'labels'

    # 备份原始标注（可选）
    backup_dir = dataset_path / 'labels_backup'
    if not backup_dir.exists():
        print(f"创建备份: {backup_dir}")
        shutil.copytree(labels_dir, backup_dir)

    # 修复所有标注文件
    label_files = list(labels_dir.glob('*.txt'))
    print(f"找到 {len(label_files)} 个标注文件")

    for i, label_file in enumerate(label_files, 1):
        fix_label_file(label_file)
        if i % 500 == 0:
            print(f"已处理 {i}/{len(label_files)} 个文件")

    print(f"\n✓ 完成！已修复 {len(label_files)} 个标注文件")
    print(f"✓ 原始文件已备份到: {backup_dir}")

    # 更新 data.yaml
    data_yaml_path = dataset_path / 'data.yaml'
    new_yaml_content = """train: images
val: images
test: images

nc: 12
names: ['car', 'cardboard box', 'forklift', 'freight container', 'helmet', 'person', 'road sign', 'safety vest', 'traffic cone', 'truck', 'van', 'wood pallet']
"""

    with open(data_yaml_path, 'w') as f:
        f.write(new_yaml_content)

    print(f"✓ 已更新 data.yaml")

    # 验证修复结果
    print("\n验证修复结果...")
    all_ids = set()
    for label_file in label_files:
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    all_ids.add(int(parts[0]))

    print(f"修复后的类别ID范围: {sorted(all_ids)}")
    print(f"预期范围: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]")

    if all_ids == set(range(12)):
        print("✓ 验证通过！所有类别ID都在正确范围内")
    else:
        missing = set(range(12)) - all_ids
        if missing:
            print(f"⚠ 警告：缺失的类别ID: {sorted(missing)}")

if __name__ == '__main__':
    main()
