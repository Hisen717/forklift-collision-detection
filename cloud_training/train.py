#!/usr/bin/env python3
"""
智川云 YOLOv8 训练脚本
优化预算使用，支持断点续训和成本追踪
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import torch

# 添加utils到路径
sys.path.append(str(Path(__file__).parent))
from utils.cost_tracker import CostTracker
from utils.monitor import TrainingMonitor


def parse_args():
    parser = argparse.ArgumentParser(description='智川云YOLOv8训练')

    # 基础配置
    parser.add_argument('--data', type=str, default='data/forklift.yaml',
                        help='数据集配置文件')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='模型配置或预训练权重')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的checkpoint路径')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=150,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像大小')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备')

    # 优化参数
    parser.add_argument('--patience', type=int, default=50,
                        help='早停耐心值')
    parser.add_argument('--amp', action='store_true', default=True,
                        help='混合精度训练')

    # 成本控制
    parser.add_argument('--cost-per-hour', type=float, default=0.99,
                        help='每小时成本（元）')
    parser.add_argument('--max-cost', type=float, default=500.0,
                        help='最大预算（元）')

    # 输出配置
    parser.add_argument('--project', type=str, default='runs/train',
                        help='项目目录')
    parser.add_argument('--name', type=str, default='forklift_yolov8n',
                        help='实验名称')

    return parser.parse_args()


def load_config(config_path):
    """加载超参数配置"""
    if Path(config_path).exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def validate_dataset(data_path):
    """
    验证数据集存在性和完整性

    Args:
        data_path: 数据集配置文件路径

    Returns:
        tuple: (训练集图像数量, 验证集图像数量)

    Raises:
        FileNotFoundError: 数据集文件或目录不存在
    """
    # 检查配置文件
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"数据集配置文件不存在: {data_path}")

    # 加载配置
    with open(data_path, 'r') as f:
        config = yaml.safe_load(f)

    # 解析路径
    dataset_root = Path(config['path'])
    if not dataset_root.is_absolute():
        # 相对路径：相对于配置文件所在目录
        dataset_root = (data_path.parent / dataset_root).resolve()

    train_rel = config.get('train', 'images/train')
    val_rel = config.get('val', 'images/val')

    train_dir = dataset_root / train_rel
    val_dir = dataset_root / val_rel

    # 检查目录存在性
    if not dataset_root.exists():
        raise FileNotFoundError(f"数据集根目录不存在: {dataset_root}")

    if not train_dir.exists():
        raise FileNotFoundError(f"训练集目录不存在: {train_dir}")

    if not val_dir.exists():
        raise FileNotFoundError(f"验证集目录不存在: {val_dir}")

    # 统计图像数量
    train_images = list(train_dir.glob('*.jpg')) + list(train_dir.glob('*.png')) + \
                   list(train_dir.glob('*.jpeg')) + list(train_dir.glob('*.JPG'))
    val_images = list(val_dir.glob('*.jpg')) + list(val_dir.glob('*.png')) + \
                 list(val_dir.glob('*.jpeg')) + list(val_dir.glob('*.JPG'))

    if len(train_images) == 0:
        raise ValueError(f"训练集目录为空: {train_dir}")

    if len(val_images) == 0:
        raise ValueError(f"验证集目录为空: {val_dir}")

    # 检查标签目录
    labels_root = dataset_root / 'labels'
    train_labels_dir = labels_root / train_rel.replace('images', 'labels').split('/')[-1]
    val_labels_dir = labels_root / val_rel.replace('images', 'labels').split('/')[-1]

    if not train_labels_dir.exists():
        print(f"⚠️  警告: 训练集标签目录不存在: {train_labels_dir}")

    if not val_labels_dir.exists():
        print(f"⚠️  警告: 验证集标签目录不存在: {val_labels_dir}")

    print(f"\n✅ 数据集验证通过:")
    print(f"   数据集根目录: {dataset_root}")
    print(f"   训练集: {len(train_images)} 张图像")
    print(f"   验证集: {len(val_images)} 张图像")
    print(f"   类别数: {config.get('nc', 'N/A')}")

    return len(train_images), len(val_images)


def main():
    args = parse_args()

    print("=" * 60)
    print("智川云 YOLOv8 叉车碰撞检测训练")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"GPU设备: {args.device}")
    print(f"模型: {args.model}")
    print(f"数据集: {args.data}")
    print(f"训练轮数: {args.epochs}")
    print(f"批次大小: {args.batch}")
    print(f"图像大小: {args.imgsz}")
    print(f"混合精度: {args.amp}")
    print(f"早停耐心: {args.patience}")
    print(f"成本限制: ¥{args.max_cost}")
    print("=" * 60)

    # 验证数据集
    print("\n[1/3] 验证数据集...")
    try:
        train_count, val_count = validate_dataset(args.data)
    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ 数据集验证失败: {e}")
        print("\n请检查:")
        print("  1. 数据集是否已上传到服务器")
        print("  2. configs/forklift.yaml 中的路径配置是否正确")
        print("  3. 数据集目录结构是否符合YOLO格式")
        sys.exit(1)

    # 初始化成本追踪器
    print("\n[2/3] 初始化成本追踪...")
    cost_tracker = CostTracker(
        cost_per_hour=args.cost_per_hour,
        max_cost=args.max_cost
    )
    cost_tracker.start()

    # 初始化训练监控器
    print("\n[3/3] 初始化训练监控...")
    monitor = TrainingMonitor(
        project=args.project,
        name=args.name
    )

    print("\n" + "=" * 60)
    print("准备就绪，开始训练...")
    print("=" * 60 + "\n")

    try:
        # 加载模型
        if args.resume:
            print(f"\n从checkpoint恢复训练: {args.resume}")
            model = YOLO(args.resume)
        else:
            print(f"\n加载预训练模型: {args.model}")
            model = YOLO(args.model)

        # 加载超参数配置
        hyp_config = load_config('configs/hyp.yaml')

        # 设置预算超限回调
        def on_train_epoch_end(trainer):
            """每轮结束检查预算"""
            if cost_tracker.is_budget_exceeded():
                print("\n" + "=" * 60)
                print("⚠️  预算已超限，自动停止训练")
                print("=" * 60)
                cost_tracker.stop()
                cost_tracker.print_status()
                trainer.stop = True

        # 注册回调
        from ultralytics.utils.callbacks import default_callbacks
        if 'on_train_epoch_end' not in default_callbacks:
            default_callbacks['on_train_epoch_end'] = []
        default_callbacks['on_train_epoch_end'].append(on_train_epoch_end)

        # 训练配置（简化版，只保留关键参数）
        train_args = {
            # 必需参数
            'data': args.data,
            'epochs': args.epochs,
            'batch': args.batch,
            'imgsz': args.imgsz,
            'device': args.device,
            'project': args.project,
            'name': args.name,

            # 训练优化
            'optimizer': 'AdamW',
            'amp': args.amp,
            'patience': args.patience,
            'cos_lr': True,
            'close_mosaic': 10,

            # 基础配置
            'exist_ok': True,
            'pretrained': True,
            'verbose': True,
            'seed': 42,
            'deterministic': True,
            'resume': bool(args.resume),

            # 验证和保存
            'val': True,
            'plots': True,
            'save_period': -1,
        }

        # 合并自定义超参数（从hyp.yaml加载）
        train_args.update(hyp_config)

        print("\n开始训练...")
        print("-" * 60)

        # 训练模型
        results = model.train(**train_args)

        print("\n" + "=" * 60)
        print("训练完成！")
        print("=" * 60)

        # 停止成本追踪
        cost_tracker.stop()
        cost_summary = cost_tracker.get_summary()

        print(f"\n训练时长: {cost_summary['duration_hours']:.2f} 小时")
        print(f"总成本: ¥{cost_summary['total_cost']:.2f}")
        print(f"剩余预算: ¥{cost_summary['remaining_budget']:.2f}")

        # 保存成本报告
        cost_tracker.save_report(f"{args.project}/{args.name}/cost_report.json")

        # 验证最佳模型
        print("\n验证最佳模型...")
        best_model = YOLO(f"{args.project}/{args.name}/weights/best.pt")
        metrics = best_model.val()

        print("\n最终指标:")
        print(f"mAP@0.5: {metrics.box.map50:.4f}")
        print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")

        # 保存训练摘要
        monitor.save_summary({
            'model': args.model,
            'epochs': args.epochs,
            'batch_size': args.batch,
            'image_size': args.imgsz,
            'final_metrics': {
                'mAP50': float(metrics.box.map50),
                'mAP50-95': float(metrics.box.map),
                'precision': float(metrics.box.mp),
                'recall': float(metrics.box.mr)
            },
            'cost': cost_summary,
            'weights': {
                'best': f"{args.project}/{args.name}/weights/best.pt",
                'last': f"{args.project}/{args.name}/weights/last.pt"
            }
        })

        print(f"\n模型权重保存在: {args.project}/{args.name}/weights/")
        print(f"TensorBoard日志: {args.project}/{args.name}/")

    except KeyboardInterrupt:
        print("\n\n训练被用户中断")
        cost_tracker.stop()
        cost_summary = cost_tracker.get_summary()
        print(f"已训练时长: {cost_summary['duration_hours']:.2f} 小时")
        print(f"已花费: ¥{cost_summary['total_cost']:.2f}")
        cost_tracker.save_report(f"{args.project}/{args.name}/cost_report_interrupted.json")

    except Exception as e:
        print(f"\n训练出错: {str(e)}")
        cost_tracker.stop()
        raise

    finally:
        print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
