#!/usr/bin/env python3
"""
云训练脚本测试套件
使用最小样本测试所有功能
"""

import os
import sys
import json
import time
import shutil
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

# 设置UTF-8编码（Windows兼容）
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

def create_minimal_dataset(output_dir, num_images=10):
    """
    创建最小测试数据集

    Args:
        output_dir: 输出目录
        num_images: 图像数量
    """
    print(f"\n[1/4] 创建最小测试数据集 ({num_images}张图像)...")

    dataset_dir = Path(output_dir)

    # 创建目录结构
    train_img_dir = dataset_dir / 'images' / 'train'
    val_img_dir = dataset_dir / 'images' / 'val'
    train_label_dir = dataset_dir / 'labels' / 'train'
    val_label_dir = dataset_dir / 'labels' / 'val'

    for d in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 生成训练集图像 (80%)
    train_count = int(num_images * 0.8)
    for i in range(train_count):
        # 创建随机图像 (640x640)
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        img_pil = Image.fromarray(img)
        img_path = train_img_dir / f'test_img_{i:04d}.jpg'
        img_pil.save(img_path, quality=95)

        # 创建对应标签 (YOLO格式)
        label_path = train_label_dir / f'test_img_{i:04d}.txt'
        # 随机生成1-3个边界框
        num_boxes = np.random.randint(1, 4)
        with open(label_path, 'w') as f:
            for _ in range(num_boxes):
                cls = np.random.randint(0, 3)  # 3个类别
                x = np.random.uniform(0.2, 0.8)
                y = np.random.uniform(0.2, 0.8)
                w = np.random.uniform(0.1, 0.3)
                h = np.random.uniform(0.1, 0.3)
                f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

    # 生成验证集图像 (20%)
    val_count = num_images - train_count
    for i in range(val_count):
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        img_pil = Image.fromarray(img)
        img_path = val_img_dir / f'test_img_{i:04d}.jpg'
        img_pil.save(img_path, quality=95)

        label_path = val_label_dir / f'test_img_{i:04d}.txt'
        num_boxes = np.random.randint(1, 4)
        with open(label_path, 'w') as f:
            for _ in range(num_boxes):
                cls = np.random.randint(0, 3)
                x = np.random.uniform(0.2, 0.8)
                y = np.random.uniform(0.2, 0.8)
                w = np.random.uniform(0.1, 0.3)
                h = np.random.uniform(0.1, 0.3)
                f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

    # 创建data.yaml
    data_yaml = dataset_dir / 'data.yaml'
    yaml_content = f"""# 测试数据集配置
path: {dataset_dir.absolute()}
train: images/train
val: images/val

nc: 3
names:
  0: forklift
  1: person
  2: obstacle
"""
    with open(data_yaml, 'w') as f:
        f.write(yaml_content)

    print(f"✅ 数据集创建完成:")
    print(f"   训练集: {train_count}张")
    print(f"   验证集: {val_count}张")
    print(f"   输出目录: {dataset_dir}")

    return str(data_yaml)


def test_dataset_validation(data_yaml_path):
    """测试数据集验证功能"""
    print(f"\n[2/4] 测试数据集验证功能...")

    from train import validate_dataset

    try:
        train_count, val_count = validate_dataset(data_yaml_path)
        print(f"✅ 数据集验证通过: 训练集{train_count}张, 验证集{val_count}张")
        return True
    except Exception as e:
        print(f"❌ 数据集验证失败: {e}")
        return False


def test_cost_tracker():
    """测试成本追踪器"""
    print(f"\n[3/4] 测试成本追踪器...")

    from utils.cost_tracker import CostTracker

    try:
        # 测试基本功能
        tracker = CostTracker(cost_per_hour=0.99, max_cost=10.0)
        tracker.start()

        time.sleep(2)  # 模拟2秒训练

        current_cost = tracker.get_current_cost()
        remaining = tracker.get_remaining_budget()

        print(f"   当前成本: ¥{current_cost:.6f}")
        print(f"   剩余预算: ¥{remaining:.2f}")

        # 测试预算超限检查
        tracker_small = CostTracker(cost_per_hour=0.99, max_cost=0.0001)
        tracker_small.start()
        time.sleep(1)

        if tracker_small.is_budget_exceeded():
            print(f"✅ 预算超限检测正常")
        else:
            print(f"⚠️  预算超限检测可能有问题")

        tracker.stop()
        tracker_small.stop()

        # 测试成本估算
        estimate = tracker.estimate_total_cost(epochs_done=1, total_epochs=150)
        if estimate:
            print(f"   估算150轮总成本: ¥{estimate['estimated_total_cost']:.2f}")

        print(f"✅ 成本追踪器测试通过")
        return True

    except Exception as e:
        print(f"❌ 成本追踪器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_monitor():
    """测试训练监控器"""
    print(f"\n[4/4] 测试训练监控器...")

    from utils.monitor import TrainingMonitor

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            monitor = TrainingMonitor(project=tmpdir, name='test_exp')

            # 测试系统统计
            stats = monitor.log_system_stats()
            print(f"   CPU: {stats['cpu_percent']:.1f}%")
            print(f"   内存: {stats['memory_percent']:.1f}%")

            if 'gpu_memory_allocated_gb' in stats:
                print(f"   GPU显存: {stats['gpu_memory_allocated_gb']:.2f}GB")

            # 测试指标记录
            monitor.log_epoch(1, {
                'train': {'loss': 2.5},
                'val': {'map50': 0.3, 'map': 0.2}
            })

            # 测试摘要保存
            monitor.save_summary({
                'model': 'yolov8n',
                'test': True
            })

            print(f"✅ 训练监控器测试通过")
            return True

    except Exception as e:
        print(f"❌ 训练监控器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_minimal(data_yaml_path, epochs=5, batch=8):
    """
    测试最小训练流程

    Args:
        data_yaml_path: 数据集配置文件
        epochs: 训练轮数
        batch: 批次大小
    """
    print(f"\n[5/5] 测试最小训练流程 ({epochs} epochs, batch={batch})...")
    print(f"⚠️  这将下载YOLOv8n模型并进行实际训练")

    try:
        from ultralytics import YOLO
        import torch

        # 检查GPU
        if torch.cuda.is_available():
            print(f"   GPU可用: {torch.cuda.get_device_name(0)}")
            device = '0'
        else:
            print(f"   使用CPU训练（速度较慢）")
            device = 'cpu'

        # 加载模型
        print(f"   加载YOLOv8n模型...")
        model = YOLO('yolov8n.pt')

        # 开始训练
        print(f"   开始训练...")
        start_time = time.time()

        results = model.train(
            data=data_yaml_path,
            epochs=epochs,
            batch=batch,
            imgsz=640,
            device=device,
            project='test_runs',
            name='minimal_test',
            exist_ok=True,
            verbose=False,
            patience=10,
            amp=True if device != 'cpu' else False
        )

        elapsed = time.time() - start_time
        time_per_epoch = elapsed / epochs

        print(f"\n✅ 训练完成!")
        print(f"   总时长: {elapsed:.1f}秒 ({elapsed/60:.2f}分钟)")
        print(f"   每轮时长: {time_per_epoch:.1f}秒")

        # 外推到完整训练
        full_epochs = 150
        full_images = 5000
        current_images = 10

        # 考虑图像数量的线性关系
        estimated_time_per_epoch = time_per_epoch * (full_images / current_images)
        estimated_total_hours = (estimated_time_per_epoch * full_epochs) / 3600

        print(f"\n📊 外推到完整训练 (5000张图像, 150轮):")
        print(f"   预计每轮时长: {estimated_time_per_epoch:.1f}秒")
        print(f"   预计总时长: {estimated_total_hours:.2f}小时")
        print(f"   预计成本: ¥{estimated_total_hours * 0.99:.2f} (RTX 3090)")

        # 验证模型
        print(f"\n   验证模型...")
        metrics = model.val()
        print(f"   mAP@0.5: {metrics.box.map50:.4f}")

        return True, {
            'elapsed_seconds': elapsed,
            'time_per_epoch': time_per_epoch,
            'estimated_full_training_hours': estimated_total_hours,
            'estimated_cost': estimated_total_hours * 0.99
        }

    except Exception as e:
        print(f"❌ 训练测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_exception_handling():
    """测试异常处理"""
    print(f"\n[6/6] 测试异常处理...")

    from train import validate_dataset

    results = []

    # 测试1: 不存在的配置文件
    print(f"   测试1: 不存在的配置文件...")
    try:
        validate_dataset('nonexistent.yaml')
        print(f"   ❌ 应该抛出FileNotFoundError")
        results.append(False)
    except FileNotFoundError as e:
        print(f"   ✅ 正确捕获: {type(e).__name__}")
        results.append(True)

    # 测试2: 空目录
    print(f"   测试2: 空数据集目录...")
    with tempfile.TemporaryDirectory() as tmpdir:
        empty_yaml = Path(tmpdir) / 'empty.yaml'
        empty_dir = Path(tmpdir) / 'empty_dataset'
        empty_dir.mkdir()
        (empty_dir / 'images' / 'train').mkdir(parents=True)
        (empty_dir / 'images' / 'val').mkdir(parents=True)

        with open(empty_yaml, 'w') as f:
            f.write(f"path: {empty_dir}\ntrain: images/train\nval: images/val\nnc: 3\n")

        try:
            validate_dataset(str(empty_yaml))
            print(f"   ❌ 应该抛出ValueError")
            results.append(False)
        except ValueError as e:
            print(f"   ✅ 正确捕获: {type(e).__name__}")
            results.append(True)

    if all(results):
        print(f"✅ 异常处理测试通过")
        return True
    else:
        print(f"⚠️  部分异常处理测试失败")
        return False


def main():
    """主测试流程"""
    print("=" * 70)
    print("云训练脚本测试套件")
    print("=" * 70)

    results = {}

    # 创建临时测试目录
    test_dir = Path(__file__).parent / 'test_runs' / 'test_dataset'
    test_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. 创建测试数据集
        data_yaml = create_minimal_dataset(test_dir, num_images=10)
        results['dataset_creation'] = True

        # 2. 测试数据集验证
        results['dataset_validation'] = test_dataset_validation(data_yaml)

        # 3. 测试成本追踪
        results['cost_tracker'] = test_cost_tracker()

        # 4. 测试监控器
        results['monitor'] = test_monitor()

        # 5. 测试异常处理
        results['exception_handling'] = test_exception_handling()

        # 6. 测试实际训练（可选）
        print("\n" + "=" * 70)
        response = input("是否执行实际训练测试？(会下载模型并训练5轮) [y/N]: ")
        if response.lower() == 'y':
            success, metrics = test_training_minimal(data_yaml, epochs=5, batch=8)
            results['training'] = success
            if metrics:
                results['training_metrics'] = metrics
        else:
            print("跳过实际训练测试")
            results['training'] = 'skipped'

        # 生成测试报告
        print("\n" + "=" * 70)
        print("测试报告")
        print("=" * 70)

        for test_name, result in results.items():
            if result == 'skipped':
                status = "⏭️  跳过"
            elif result is True:
                status = "✅ 通过"
            elif isinstance(result, dict):
                status = "✅ 通过"
            else:
                status = "❌ 失败"

            print(f"{test_name:30s}: {status}")

            if isinstance(result, dict):
                for k, v in result.items():
                    print(f"  {k}: {v}")

        # 保存报告
        report_path = Path(__file__).parent / 'test_runs' / 'test_report.json'
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with open(report_path, 'w') as f:
            json.dump({
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'results': results
            }, f, indent=2)

        print(f"\n报告已保存: {report_path}")

        # 统计
        passed = sum(1 for r in results.values() if r is True or isinstance(r, dict))
        total = len([r for r in results.values() if r != 'skipped'])

        print(f"\n总计: {passed}/{total} 测试通过")

        if passed == total:
            print("\n🎉 所有测试通过!")
            return 0
        else:
            print("\n⚠️  部分测试失败")
            return 1

    except Exception as e:
        print(f"\n❌ 测试过程出错: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
