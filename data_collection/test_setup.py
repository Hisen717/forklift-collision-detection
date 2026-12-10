#!/usr/bin/env python3
"""
快速测试脚本 - 验证数据收集系统是否正常工作
"""
import sys
import subprocess
from pathlib import Path

def test_dependencies():
    """测试依赖包"""
    print("测试依赖包...")

    required_packages = [
        'requests',
        'pillow',
        'cv2',
        'numpy',
        'pandas',
        'tqdm',
        'yt_dlp',
        'albumentations',
    ]

    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                __import__('cv2')
            elif package == 'pillow':
                __import__('PIL')
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (缺失)")
            missing.append(package)

    if missing:
        print(f"\n缺失的包: {', '.join(missing)}")
        print("请运行: pip install -r requirements.txt")
        return False

    return True

def test_scripts():
    """测试脚本是否可执行"""
    print("\n测试脚本...")

    scripts = [
        'download_coco.py',
        'download_open_images.py',
        'crawl_youtube.py',
        'crawl_bilibili.py',
        'video_to_frames.py',
        'data_augmentation.py',
        'dataset_manager.py',
        'run_collection.py',
    ]

    scripts_dir = Path(__file__).parent

    for script in scripts:
        script_path = scripts_dir / script
        if script_path.exists():
            print(f"  ✓ {script}")
        else:
            print(f"  ✗ {script} (不存在)")
            return False

    return True

def test_directories():
    """测试目录结构"""
    print("\n测试目录结构...")

    base_dir = Path(__file__).parent.parent / 'datasets'

    dirs = [
        'raw',
        'processed',
        'final',
    ]

    for dir_name in dirs:
        dir_path = base_dir / dir_name
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {dir_path}")

    return True

def test_network():
    """测试网络连接"""
    print("\n测试网络连接...")

    import requests

    urls = [
        ('COCO', 'http://cocodataset.org'),
        ('Open Images', 'https://storage.googleapis.com/openimages/web/index.html'),
        ('YouTube', 'https://www.youtube.com'),
    ]

    for name, url in urls:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"  ✓ {name}")
            else:
                print(f"  ⚠ {name} (状态码: {response.status_code})")
        except Exception as e:
            print(f"  ✗ {name} (连接失败)")

    return True

def run_quick_test():
    """运行快速测试"""
    print("="*60)
    print("数据收集系统 - 快速测试")
    print("="*60)

    tests = [
        ("依赖包", test_dependencies),
        ("脚本文件", test_scripts),
        ("目录结构", test_directories),
        ("网络连接", test_network),
    ]

    results = []

    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n测试失败: {e}")
            results.append((name, False))

    print("\n" + "="*60)
    print("测试结果:")
    print("="*60)

    all_passed = True
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"  {name}: {status}")
        if not result:
            all_passed = False

    print("="*60)

    if all_passed:
        print("\n所有测试通过！可以开始数据收集。")
        print("\n运行命令:")
        print("  python run_collection.py --output ../datasets --budget")
    else:
        print("\n部分测试失败，请检查配置。")

    return all_passed

if __name__ == '__main__':
    success = run_quick_test()
    sys.exit(0 if success else 1)
