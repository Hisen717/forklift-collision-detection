#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量训练系统测试脚本
验证所有组件是否正常工作
"""

import sys
import io
from pathlib import Path
import json

# 设置UTF-8输出
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def test_file_exists(file_path: str, description: str) -> bool:
    """测试文件是否存在"""
    path = Path(file_path)
    if path.exists():
        print(f"[OK] {description}: {file_path}")
        return True
    else:
        print(f"[FAIL] {description}不存在: {file_path}")
        return False


def test_python_syntax(file_path: str) -> bool:
    """测试Python文件语法"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            compile(f.read(), file_path, 'exec')
        return True
    except SyntaxError as e:
        print(f"[FAIL] 语法错误 {file_path}: {e}")
        return False


def test_imports():
    """测试必要的Python包"""
    print("\n" + "="*80)
    print("测试Python依赖")
    print("="*80)

    required_packages = {
        'ultralytics': 'YOLO训练框架',
        'pandas': '数据分析',
        'yaml': 'YAML配置',
        'matplotlib': '可视化',
        'seaborn': '高级可视化',
    }

    all_ok = True
    for package, description in required_packages.items():
        try:
            __import__(package)
            print(f"[OK] {package}: {description}")
        except ImportError:
            print(f"[WARN] {package}未安装: {description}")
            print(f"       安装命令: pip install {package}")
            all_ok = False

    return all_ok


def test_experiment_config():
    """测试实验配置"""
    print("\n" + "="*80)
    print("测试实验配置")
    print("="*80)

    try:
        # 导入实验配置
        sys.path.insert(0, str(Path(__file__).parent))
        from run_experiments import EXPERIMENTS

        print(f"[OK] 实验配置加载成功")
        print(f"     实验总数: {len(EXPERIMENTS)}")

        # 验证每个实验配置
        required_fields = ['id', 'description', 'model', 'epochs', 'batch', 'imgsz']
        for exp in EXPERIMENTS:
            for field in required_fields:
                if field not in exp:
                    print(f"[FAIL] 实验 {exp.get('id', 'unknown')} 缺少字段: {field}")
                    return False

        print(f"[OK] 所有实验配置验证通过")

        # 打印实验列表
        print("\n实验列表:")
        for i, exp in enumerate(EXPERIMENTS, 1):
            print(f"  {i}. {exp['id']}: {exp['description']}")

        return True

    except Exception as e:
        print(f"[FAIL] 实验配置加载失败: {e}")
        return False


def test_data_config():
    """测试数据集配置"""
    print("\n" + "="*80)
    print("测试数据集配置")
    print("="*80)

    config_file = Path("configs/forklift.yaml")

    if not config_file.exists():
        print(f"[WARN] 数据集配置文件不存在: {config_file}")
        print(f"       这是正常的，请在云服务器上配置")
        return True

    try:
        import yaml
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        print(f"[OK] 数据集配置加载成功")
        print(f"     类别数: {config.get('nc', 'N/A')}")
        print(f"     类别名: {config.get('names', 'N/A')}")

        return True

    except Exception as e:
        print(f"[FAIL] 数据集配置加载失败: {e}")
        return False


def main():
    """主测试函数"""
    print("="*80)
    print("叉车碰撞检测 - 批量训练系统测试")
    print("="*80)

    all_tests_passed = True

    # 测试文件存在性
    print("\n" + "="*80)
    print("测试文件完整性")
    print("="*80)

    files_to_test = [
        ("run_experiments.py", "批量训练主脚本"),
        ("start_experiments.sh", "启动脚本"),
        ("analyze_results.py", "结果分析工具"),
        ("deploy_best_model.py", "模型部署工具"),
        ("auto_data_collection.py", "数据自动化指南"),
        ("README_BATCH_TRAINING.md", "主README"),
        ("QUICK_START.md", "快速启动指南"),
        ("README_EXPERIMENTS.md", "详细实验说明"),
        ("DELIVERY_CHECKLIST.md", "交付清单"),
    ]

    for file_path, description in files_to_test:
        if not test_file_exists(file_path, description):
            all_tests_passed = False

    # 测试Python文件语法
    print("\n" + "="*80)
    print("测试Python文件语法")
    print("="*80)

    python_files = [
        "run_experiments.py",
        "analyze_results.py",
        "deploy_best_model.py",
        "auto_data_collection.py",
    ]

    for file_path in python_files:
        if Path(file_path).exists():
            if test_python_syntax(file_path):
                print(f"[OK] {file_path} 语法正确")
            else:
                all_tests_passed = False

    # 测试Python依赖
    if not test_imports():
        all_tests_passed = False
        print("\n[WARN] 部分依赖未安装，但这在本地环境是正常的")
        print("       请在云服务器上安装: pip install ultralytics pandas pyyaml matplotlib seaborn")

    # 测试实验配置
    if not test_experiment_config():
        all_tests_passed = False

    # 测试数据集配置
    test_data_config()

    # 总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)

    if all_tests_passed:
        print("[SUCCESS] 所有核心测试通过！")
        print("\n下一步:")
        print("1. 上传代码到云服务器")
        print("2. 在服务器上安装依赖: pip install ultralytics pandas pyyaml matplotlib seaborn")
        print("3. 配置数据集: configs/forklift.yaml")
        print("4. 启动训练: bash start_experiments.sh")
    else:
        print("[FAIL] 部分测试失败，请检查上述错误")
        sys.exit(1)


if __name__ == '__main__':
    main()
