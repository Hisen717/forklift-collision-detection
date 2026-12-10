#!/usr/bin/env python3
"""
批量训练脚本 - 10个模型横向对比实验
目标：提升召回率和mAP50-95
"""

import os
import sys
import json
import yaml
import subprocess
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import pandas as pd

# 实验配置：10个不同的模型/参数组合
EXPERIMENTS = [
    {
        "id": "exp01_yolov8n_baseline",
        "description": "YOLOv8n基线（当前配置）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp02_yolov8s_larger",
        "description": "YOLOv8s更大模型（提升容量）",
        "model": "yolov8s.pt",
        "epochs": 150,
        "batch": 12,  # 减小batch适应更大模型
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp03_focal_loss",
        "description": "Focal Loss（解决类别不平衡，提升召回率）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        # 调整损失权重，增加分类损失权重
        "box": 7.5,
        "cls": 1.0,  # 增加分类损失权重
        "dfl": 1.5,
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp04_heavy_augmentation",
        "description": "强数据增强（Mosaic+MixUp+CopyPaste）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        # 强数据增强
        "hsv_h": 0.03,  # 增加色调变化
        "hsv_s": 0.9,   # 增加饱和度变化
        "hsv_v": 0.6,   # 增加亮度变化
        "degrees": 10.0,  # 增加旋转
        "translate": 0.2,  # 增加平移
        "scale": 0.9,      # 增加缩放
        "shear": 5.0,      # 增加剪切
        "perspective": 0.001,  # 增加透视变换
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.15,      # 启用MixUp
        "copy_paste": 0.1,  # 启用CopyPaste
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp05_multiscale",
        "description": "多尺度训练（提升不同尺寸目标检测）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "scale": 0.9,  # 更大的尺度变化
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp06_sgd_optimizer",
        "description": "SGD优化器（传统优化器对比）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "SGD",
        "lr0": 0.01,  # SGD需要更大学习率
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp07_high_resolution",
        "description": "高分辨率输入（imgsz=800，提升小目标检测）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 12,  # 减小batch适应更大输入
        "imgsz": 800,  # 提高输入分辨率
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp08_lower_conf_threshold",
        "description": "降低置信度阈值训练（提升召回率）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        # 调整损失权重，降低分类损失，提升召回
        "box": 7.5,
        "cls": 0.3,  # 降低分类损失权重
        "dfl": 1.5,
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp09_yolov8m_medium",
        "description": "YOLOv8m中等模型（平衡精度和速度）",
        "model": "yolov8m.pt",
        "epochs": 150,
        "batch": 8,  # 更大模型需要更小batch
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "close_mosaic": 10,
    },
    {
        "id": "exp10_long_training",
        "description": "长周期训练（epochs=200，充分收敛）",
        "model": "yolov8n.pt",
        "epochs": 200,  # 增加训练轮数
        "batch": 16,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "patience": 80,  # 增加早停耐心值
        "cos_lr": True,
        "close_mosaic": 15,  # 更晚关闭mosaic
    },
    {
        "id": "exp11_optimized_recall",
        "description": "优化版：平衡mAP和Recall（目标：mAP50≈75-80%, mAP50-95≈50-58%, Recall≥0.7）",
        "model": "yolov8n.pt",
        "epochs": 150,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.0015,  # 稍微提高学习率，加快收敛
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        # 关键调整：平衡损失权重
        "box": 8.0,      # 增加定位损失权重
        "cls": 0.7,      # 中等分类损失（不要太高也不要太低）
        "dfl": 1.5,
        # 强数据增强
        "hsv_h": 0.025,
        "hsv_s": 0.8,
        "hsv_v": 0.5,
        "degrees": 5.0,
        "translate": 0.15,
        "scale": 0.7,
        "shear": 3.0,
        "perspective": 0.0005,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,      # 适度MixUp
        "copy_paste": 0.05,  # 适度CopyPaste
        "cos_lr": True,
        "close_mosaic": 10,
        "patience": 50,
    },
    {
        "id": "exp12_safety_critical",
        "description": "安全关键型优化：激进提升Recall（目标Recall≥0.7，允许误报）",
        "model": "yolov8s.pt",  # 使用更大模型，增加容量
        "epochs": 200,  # 更长训练周期
        "batch": 12,    # 减小batch以适应更大模型
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.001,   # 回到标准学习率，更稳定
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 5.0,  # 更长预热
        # 关键调整：激进优化Recall
        "box": 10.0,     # 增加定位损失（重点）
        "cls": 0.2,      # 大幅降低分类损失（允许误报）
        "dfl": 1.5,
        # 适度数据增强（避免过度）
        "hsv_h": 0.015,
        "hsv_s": 0.6,
        "hsv_v": 0.4,
        "degrees": 3.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 2.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.05,   # 减少MixUp
        "copy_paste": 0.0,  # 禁用CopyPaste
        "cos_lr": True,
        "close_mosaic": 15,  # 更晚关闭mosaic
        "patience": 100,  # 增加早停耐心值
    },
]


class ExperimentRunner:
    """实验运行器"""

    def __init__(self, data_config: str, output_dir: str = "experiments"):
        self.data_config = Path(data_config)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.results = []
        self.start_time = None

    def create_hyp_config(self, exp_config: Dict[str, Any]) -> Path:
        """为每个实验创建超参数配置文件"""
        hyp_file = self.output_dir / f"{exp_config['id']}_hyp.yaml"

        # 提取超参数（排除非超参数字段）
        exclude_keys = {'id', 'description', 'model', 'epochs', 'batch',
                       'imgsz', 'optimizer', 'cos_lr', 'close_mosaic', 'patience'}

        hyp_config = {k: v for k, v in exp_config.items() if k not in exclude_keys}

        with open(hyp_file, 'w') as f:
            yaml.dump(hyp_config, f, default_flow_style=False)

        return hyp_file

    def run_experiment(self, exp_config: Dict[str, Any]) -> Dict[str, Any]:
        """运行单个实验"""
        exp_id = exp_config['id']
        print("\n" + "=" * 80)
        print(f"开始实验: {exp_id}")
        print(f"描述: {exp_config['description']}")
        print("=" * 80)

        # 创建超参数配置文件
        hyp_file = self.create_hyp_config(exp_config)

        # 构建训练命令
        cmd = [
            "yolo", "detect", "train",
            f"data={self.data_config}",
            f"model={exp_config['model']}",
            f"epochs={exp_config['epochs']}",
            f"batch={exp_config['batch']}",
            f"imgsz={exp_config['imgsz']}",
            f"project={self.output_dir}",
            f"name={exp_id}",
            "device=0",
            "amp=True",
            f"patience={exp_config.get('patience', 50)}",
            f"optimizer={exp_config.get('optimizer', 'AdamW')}",
            f"cos_lr={exp_config.get('cos_lr', True)}",
            f"close_mosaic={exp_config.get('close_mosaic', 10)}",
            "exist_ok=True",
            "pretrained=True",
            "verbose=True",
            "plots=True",
        ]

        # 添加超参数
        for key, value in exp_config.items():
            if key not in {'id', 'description', 'model', 'epochs', 'batch',
                          'imgsz', 'optimizer', 'cos_lr', 'close_mosaic', 'patience'}:
                cmd.append(f"{key}={value}")

        print(f"\n执行命令: {' '.join(cmd)}\n")

        # 记录开始时间
        exp_start = time.time()

        try:
            # 运行训练
            result = subprocess.run(
                cmd,
                capture_output=False,  # 实时输出到终端
                text=True,
                check=True
            )

            # 计算训练时长
            duration = time.time() - exp_start

            # 读取训练结果
            results_file = self.output_dir / exp_id / "results.csv"
            if results_file.exists():
                df = pd.read_csv(results_file)
                # 获取最后一行（最佳结果）
                last_row = df.iloc[-1]

                metrics = {
                    'experiment_id': exp_id,
                    'description': exp_config['description'],
                    'model': exp_config['model'],
                    'epochs_trained': len(df),
                    'batch_size': exp_config['batch'],
                    'image_size': exp_config['imgsz'],
                    'optimizer': exp_config.get('optimizer', 'AdamW'),
                    'precision': float(last_row.get('metrics/precision(B)', 0)),
                    'recall': float(last_row.get('metrics/recall(B)', 0)),
                    'mAP50': float(last_row.get('metrics/mAP50(B)', 0)),
                    'mAP50_95': float(last_row.get('metrics/mAP50-95(B)', 0)),
                    'training_time_hours': duration / 3600,
                    'status': 'completed',
                    'weights_path': str(self.output_dir / exp_id / "weights" / "best.pt"),
                }
            else:
                # 如果没有results.csv，尝试读取其他指标
                metrics = {
                    'experiment_id': exp_id,
                    'description': exp_config['description'],
                    'model': exp_config['model'],
                    'epochs_trained': exp_config['epochs'],
                    'batch_size': exp_config['batch'],
                    'image_size': exp_config['imgsz'],
                    'optimizer': exp_config.get('optimizer', 'AdamW'),
                    'training_time_hours': duration / 3600,
                    'status': 'completed_no_metrics',
                    'weights_path': str(self.output_dir / exp_id / "weights" / "best.pt"),
                }

            print(f"\n✅ 实验 {exp_id} 完成")
            print(f"   训练时长: {duration/3600:.2f} 小时")
            if 'recall' in metrics:
                print(f"   召回率: {metrics['recall']:.4f}")
                print(f"   mAP50: {metrics['mAP50']:.4f}")
                print(f"   mAP50-95: {metrics['mAP50_95']:.4f}")

            return metrics

        except subprocess.CalledProcessError as e:
            print(f"\n❌ 实验 {exp_id} 失败: {e}")
            return {
                'experiment_id': exp_id,
                'description': exp_config['description'],
                'model': exp_config['model'],
                'status': 'failed',
                'error': str(e),
            }
        except Exception as e:
            print(f"\n❌ 实验 {exp_id} 出错: {e}")
            return {
                'experiment_id': exp_id,
                'description': exp_config['description'],
                'model': exp_config['model'],
                'status': 'error',
                'error': str(e),
            }

    def run_all_experiments(self, parallel: bool = False):
        """运行所有实验"""
        self.start_time = time.time()

        print("\n" + "=" * 80)
        print("批量训练实验开始")
        print(f"总实验数: {len(EXPERIMENTS)}")
        print(f"数据集配置: {self.data_config}")
        print(f"输出目录: {self.output_dir}")
        print(f"并行模式: {'是' if parallel else '否（顺序执行）'}")
        print("=" * 80)

        if parallel:
            print("\n⚠️  并行模式暂未实现，将顺序执行")

        # 顺序执行所有实验
        for i, exp_config in enumerate(EXPERIMENTS, 1):
            print(f"\n进度: [{i}/{len(EXPERIMENTS)}]")
            result = self.run_experiment(exp_config)
            self.results.append(result)

            # 保存中间结果
            self.save_results()

        # 生成最终报告
        self.generate_report()

        total_time = time.time() - self.start_time
        print("\n" + "=" * 80)
        print("所有实验完成！")
        print(f"总耗时: {total_time/3600:.2f} 小时")
        print(f"结果保存在: {self.output_dir / 'comparison_report.csv'}")
        print("=" * 80)

    def save_results(self):
        """保存实验结果"""
        results_file = self.output_dir / "experiment_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

    def generate_report(self):
        """生成对比报告"""
        if not self.results:
            print("没有实验结果")
            return

        # 转换为DataFrame
        df = pd.DataFrame(self.results)

        # 只保留成功的实验
        df_success = df[df['status'] == 'completed'].copy()

        if len(df_success) == 0:
            print("没有成功完成的实验")
            return

        # 按召回率排序
        df_success = df_success.sort_values('recall', ascending=False)

        # 保存CSV
        csv_file = self.output_dir / "comparison_report.csv"
        df_success.to_csv(csv_file, index=False, encoding='utf-8-sig')

        # 生成Markdown报告
        self.generate_markdown_report(df_success)

        # 打印摘要
        print("\n" + "=" * 80)
        print("实验结果摘要（按召回率排序）")
        print("=" * 80)
        print(f"\n{'排名':<4} {'实验ID':<25} {'召回率':<10} {'mAP50':<10} {'mAP50-95':<10} {'模型':<12}")
        print("-" * 80)

        for i, row in enumerate(df_success.itertuples(), 1):
            print(f"{i:<4} {row.experiment_id:<25} {row.recall:<10.4f} {row.mAP50:<10.4f} "
                  f"{row.mAP50_95:<10.4f} {row.model:<12}")

        print("\n最佳配置（召回率最高）:")
        best = df_success.iloc[0]
        print(f"  实验ID: {best['experiment_id']}")
        print(f"  描述: {best['description']}")
        print(f"  召回率: {best['recall']:.4f}")
        print(f"  mAP50: {best['mAP50']:.4f}")
        print(f"  mAP50-95: {best['mAP50_95']:.4f}")
        print(f"  权重路径: {best['weights_path']}")

    def generate_markdown_report(self, df: pd.DataFrame):
        """生成Markdown格式报告"""
        report_file = self.output_dir / "EXPERIMENT_REPORT.md"

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 叉车碰撞检测模型优化实验报告\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**实验总数**: {len(EXPERIMENTS)}\n")
            f.write(f"**成功实验**: {len(df)}\n\n")

            f.write("## 实验目标\n\n")
            f.write("- 提升召回率（当前45.7% → 目标60%+）\n")
            f.write("- 提升mAP50-95（当前40.0% → 目标50%+）\n")
            f.write("- 探索不同模型架构和训练策略\n\n")

            f.write("## 实验结果对比\n\n")
            f.write("| 排名 | 实验ID | 描述 | 召回率 | mAP50 | mAP50-95 | 精确率 | 模型 | 训练时长(h) |\n")
            f.write("|------|--------|------|--------|-------|----------|--------|------|-------------|\n")

            for i, row in enumerate(df.itertuples(), 1):
                f.write(f"| {i} | {row.experiment_id} | {row.description} | "
                       f"{row.recall:.4f} | {row.mAP50:.4f} | {row.mAP50_95:.4f} | "
                       f"{row.precision:.4f} | {row.model} | {row.training_time_hours:.2f} |\n")

            f.write("\n## 最佳配置推荐\n\n")
            best = df.iloc[0]
            f.write(f"**实验ID**: {best['experiment_id']}\n\n")
            f.write(f"**描述**: {best['description']}\n\n")
            f.write(f"**性能指标**:\n")
            f.write(f"- 召回率: {best['recall']:.4f}\n")
            f.write(f"- 精确率: {best['precision']:.4f}\n")
            f.write(f"- mAP50: {best['mAP50']:.4f}\n")
            f.write(f"- mAP50-95: {best['mAP50_95']:.4f}\n\n")
            f.write(f"**权重路径**: `{best['weights_path']}`\n\n")

            f.write("## 关键发现\n\n")
            f.write("### 召回率提升策略\n\n")

            # 分析哪些策略有效
            if len(df) >= 3:
                top3 = df.head(3)
                f.write("召回率Top 3实验的共同特点:\n\n")
                for i, row in enumerate(top3.itertuples(), 1):
                    f.write(f"{i}. **{row.experiment_id}**: {row.description}\n")
                    f.write(f"   - 召回率: {row.recall:.4f}\n")
                    f.write(f"   - mAP50-95: {row.mAP50_95:.4f}\n\n")

            f.write("### 模型大小对比\n\n")
            model_groups = df.groupby('model').agg({
                'recall': 'mean',
                'mAP50_95': 'mean',
                'training_time_hours': 'mean'
            }).round(4)
            f.write(model_groups.to_markdown())
            f.write("\n\n")

            f.write("## 下一步建议\n\n")
            f.write("1. 使用最佳配置进行更长周期训练（300+ epochs）\n")
            f.write("2. 尝试模型集成（ensemble）提升性能\n")
            f.write("3. 收集更多困难样本进行针对性训练\n")
            f.write("4. 在真实场景中验证最佳模型\n")

        print(f"\n📄 Markdown报告已生成: {report_file}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='批量训练实验')
    parser.add_argument('--data', type=str, default='configs/forklift.yaml',
                       help='数据集配置文件')
    parser.add_argument('--output', type=str, default='experiments',
                       help='输出目录')
    parser.add_argument('--parallel', action='store_true',
                       help='并行运行（暂未实现）')
    parser.add_argument('--experiments', type=str, nargs='+',
                       help='指定要运行的实验ID（默认运行全部）')

    args = parser.parse_args()

    # 过滤实验
    global EXPERIMENTS
    experiments = EXPERIMENTS
    if args.experiments:
        experiments = [exp for exp in EXPERIMENTS if exp['id'] in args.experiments]
        print(f"将运行 {len(experiments)} 个指定实验")

    # 创建运行器
    runner = ExperimentRunner(
        data_config=args.data,
        output_dir=args.output
    )

    # 临时替换全局实验列表
    original_experiments = EXPERIMENTS
    EXPERIMENTS = experiments

    try:
        # 运行实验
        runner.run_all_experiments(parallel=args.parallel)
    finally:
        EXPERIMENTS = original_experiments


if __name__ == '__main__':
    main()
