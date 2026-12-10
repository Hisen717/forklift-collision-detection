import os
import re
from pathlib import Path

# 定义需要修复的模式
fixes = [
    # classifier/train_example.py
    ('classifier/train_example.py', [
        (r'^from classifier\.', 'from .'),
        (r'^from taxonomy\.', 'from ..taxonomy.'),
    ]),
    # few_shot/examples.py
    ('few_shot/examples.py', [
        (r'^from contrastive_learning import', 'from .contrastive_learning import'),
        (r'^from prototypical_networks import', 'from .prototypical_networks import'),
        (r'^from meta_learning import', 'from .meta_learning import'),
        (r'^from data_augmentation import', 'from .data_augmentation import'),
    ]),
]

for file_path, patterns in fixes:
    full_path = Path(file_path)
    if full_path.exists():
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original = content
        for pattern, replacement in patterns:
            content = re.sub(pattern, replacement, content, flags=re.MULTILINE)
        
        if content != original:
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"Fixed: {file_path}")
        else:
            print(f"No changes: {file_path}")
    else:
        print(f"Not found: {file_path}")

print("\nDone!")
