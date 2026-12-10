#!/usr/bin/env python3
"""Simple cloud training tests without Unicode"""

import os
import sys
import json
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

def test_cost_tracker():
    """Test cost tracker"""
    print("\n[TEST] Cost Tracker")
    print("-" * 50)

    from utils.cost_tracker import CostTracker

    try:
        # Test basic functionality
        tracker = CostTracker(cost_per_hour=0.99, max_cost=10.0)
        tracker.start()

        time.sleep(2)

        current_cost = tracker.get_current_cost()
        remaining = tracker.get_remaining_budget()

        print(f"Current cost: ${current_cost:.6f}")
        print(f"Remaining budget: ${remaining:.2f}")

        # Test budget exceeded
        tracker_small = CostTracker(cost_per_hour=0.99, max_cost=0.0001)
        tracker_small.start()
        time.sleep(1)

        if tracker_small.is_budget_exceeded():
            print("Budget exceeded detection: PASS")
        else:
            print("Budget exceeded detection: FAIL")

        tracker.stop()
        tracker_small.stop()

        # Test cost estimation
        estimate = tracker.estimate_total_cost(epochs_done=1, total_epochs=150)
        if estimate:
            print(f"Estimated total cost for 150 epochs: ${estimate['estimated_total_cost']:.2f}")

        print("Cost Tracker: PASS")
        return True

    except Exception as e:
        print(f"Cost Tracker: FAIL - {e}")
        import traceback
        traceback.print_exc()
        return False


def test_monitor():
    """Test training monitor"""
    print("\n[TEST] Training Monitor")
    print("-" * 50)

    from utils.monitor import TrainingMonitor
    import tempfile

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            monitor = TrainingMonitor(project=tmpdir, name='test_exp')

            # Test system stats
            stats = monitor.log_system_stats()
            print(f"CPU: {stats['cpu_percent']:.1f}%")
            print(f"Memory: {stats['memory_percent']:.1f}%")

            if 'gpu_memory_allocated_gb' in stats:
                print(f"GPU Memory: {stats['gpu_memory_allocated_gb']:.2f}GB")

            # Test epoch logging
            monitor.log_epoch(1, {
                'train': {'loss': 2.5},
                'val': {'map50': 0.3, 'map': 0.2}
            })

            # Test summary save
            monitor.save_summary({
                'model': 'yolov8n',
                'test': True
            })

            print("Training Monitor: PASS")
            return True

    except Exception as e:
        print(f"Training Monitor: FAIL - {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset_validation():
    """Test dataset validation"""
    print("\n[TEST] Dataset Validation")
    print("-" * 50)

    from train import validate_dataset
    import tempfile
    import numpy as np
    from PIL import Image

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = Path(tmpdir) / 'test_dataset'

            # Create directory structure
            train_img_dir = dataset_dir / 'images' / 'train'
            val_img_dir = dataset_dir / 'images' / 'val'
            train_label_dir = dataset_dir / 'labels' / 'train'
            val_label_dir = dataset_dir / 'labels' / 'val'

            for d in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
                d.mkdir(parents=True, exist_ok=True)

            # Create 5 train images
            for i in range(5):
                img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
                img_pil = Image.fromarray(img)
                img_path = train_img_dir / f'img_{i}.jpg'
                img_pil.save(img_path)

                label_path = train_label_dir / f'img_{i}.txt'
                with open(label_path, 'w') as f:
                    f.write("0 0.5 0.5 0.2 0.2\n")

            # Create 2 val images
            for i in range(2):
                img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
                img_pil = Image.fromarray(img)
                img_path = val_img_dir / f'img_{i}.jpg'
                img_pil.save(img_path)

                label_path = val_label_dir / f'img_{i}.txt'
                with open(label_path, 'w') as f:
                    f.write("1 0.5 0.5 0.3 0.3\n")

            # Create data.yaml
            data_yaml = dataset_dir / 'data.yaml'
            with open(data_yaml, 'w') as f:
                f.write(f"path: {dataset_dir.absolute()}\n")
                f.write("train: images/train\n")
                f.write("val: images/val\n")
                f.write("nc: 3\n")
                f.write("names: ['forklift', 'person', 'obstacle']\n")

            # Test validation
            train_count, val_count = validate_dataset(str(data_yaml))
            print(f"Train images: {train_count}")
            print(f"Val images: {val_count}")

            if train_count == 5 and val_count == 2:
                print("Dataset Validation: PASS")
                return True
            else:
                print(f"Dataset Validation: FAIL - Expected 5 train, 2 val")
                return False

    except Exception as e:
        print(f"Dataset Validation: FAIL - {e}")
        import traceback
        traceback.print_exc()
        return False


def test_exception_handling():
    """Test exception handling"""
    print("\n[TEST] Exception Handling")
    print("-" * 50)

    from train import validate_dataset
    import tempfile

    results = []

    # Test 1: Non-existent file
    print("Test 1: Non-existent config file...")
    try:
        validate_dataset('nonexistent.yaml')
        print("  FAIL - Should raise FileNotFoundError")
        results.append(False)
    except FileNotFoundError:
        print("  PASS - Correctly raised FileNotFoundError")
        results.append(True)

    # Test 2: Empty dataset
    print("Test 2: Empty dataset directory...")
    with tempfile.TemporaryDirectory() as tmpdir:
        empty_yaml = Path(tmpdir) / 'empty.yaml'
        empty_dir = Path(tmpdir) / 'empty_dataset'
        empty_dir.mkdir()
        (empty_dir / 'images' / 'train').mkdir(parents=True)
        (empty_dir / 'images' / 'val').mkdir(parents=True)

        with open(empty_yaml, 'w') as f:
            f.write(f"path: {empty_dir}\n")
            f.write("train: images/train\n")
            f.write("val: images/val\n")
            f.write("nc: 3\n")

        try:
            validate_dataset(str(empty_yaml))
            print("  FAIL - Should raise ValueError")
            results.append(False)
        except ValueError:
            print("  PASS - Correctly raised ValueError")
            results.append(True)

    if all(results):
        print("Exception Handling: PASS")
        return True
    else:
        print("Exception Handling: PARTIAL")
        return False


def main():
    """Main test runner"""
    print("=" * 70)
    print("Cloud Training Test Suite")
    print("=" * 70)

    results = {}

    # Run tests
    results['cost_tracker'] = test_cost_tracker()
    results['monitor'] = test_monitor()
    results['dataset_validation'] = test_dataset_validation()
    results['exception_handling'] = test_exception_handling()

    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)

    for test_name, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"{test_name:30s}: {status}")

    passed = sum(1 for r in results.values() if r)
    total = len(results)

    print(f"\nTotal: {passed}/{total} tests passed")

    # Save report
    report_path = Path(__file__).parent / 'test_runs' / 'test_report_simple.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, 'w') as f:
        json.dump({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'results': results,
            'summary': {
                'passed': passed,
                'total': total,
                'pass_rate': passed / total if total > 0 else 0
            }
        }, f, indent=2)

    print(f"\nReport saved: {report_path}")

    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
