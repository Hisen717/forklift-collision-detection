#!/usr/bin/env python3
"""
快速启动脚本 - 解决依赖冲突，优先下载COCO数据
"""
import os
import sys
import subprocess
from pathlib import Path

def main():
    print("=" * 60)
    print("叉车碰撞检测 - 快速数据收集")
    print("=" * 60)

    # 1. 先只下载COCO数据集（最稳定）
    print("\n阶段1: 下载COCO数据集")
    print("-" * 60)

    datasets_dir = Path("../datasets")
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # 使用简化的COCO下载器
    print("\n正在下载COCO标注文件...")
    print("提示：标注文件约241MB，请耐心等待...")

    try:
        subprocess.run([
            sys.executable,
            "download_coco_simple.py",
            "--output", str(datasets_dir),
            "--max-images", "1500"
        ], check=True)
        print("✓ COCO数据集下载完成")
    except subprocess.CalledProcessError as e:
        print(f"✗ COCO下载失败: {e}")
        print("\n建议：")
        print("1. 检查网络连接")
        print("2. 手动下载标注文件：")
        print("   http://images.cocodataset.org/annotations/annotations_trainval2017.zip")
        print("   保存到：datasets/raw/coco/annotations.zip")
        print("\n数据收集中止，请解决上述问题后重试")
        return False

    # 2. 数据增强（可选）
    print("\n阶段2: 数据增强（可选）")
    print("-" * 60)

    coco_images = datasets_dir / "processed" / "coco" / "images"
    if coco_images.exists():
        try:
            subprocess.run([
                sys.executable,
                "data_augmentation.py",
                "--input", str(coco_images),
                "--output", str(datasets_dir),
                "--aug-per-image", "2",
                "--light"
            ], check=True)
            print("✓ 数据增强完成")
        except Exception as e:
            print(f"✗ 数据增强失败: {e}")

    # 3. 统计
    print("\n" + "=" * 60)
    print("数据收集完成！")
    print("=" * 60)

    # 统计图像数量
    if coco_images.exists():
        image_count = len(list(coco_images.rglob("*.jpg")))
        print(f"总图像数: {image_count}")
        print(f"数据集位置: {datasets_dir.absolute()}")
        print("\n下一步：")
        print("1. 运行自动标注：python ../auto_labeling/run_auto_labeling.py")
        print("2. 上传到智川云训练")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
