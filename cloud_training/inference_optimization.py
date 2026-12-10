#!/usr/bin/env python3
"""
推理优化脚本 - 测试不同置信度阈值
使用exp01最佳模型，通过降低置信度阈值来提升召回率
同时利用多帧碰撞检测进行后处理过滤
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from datetime import datetime

# 假设YOLO已安装
try:
    from ultralytics import YOLO
except ImportError:
    print("请先安装ultralytics: pip install ultralytics")
    sys.exit(1)


class InferenceOptimizer:
    """推理优化器 - 测试不同阈值组合"""

    def __init__(self, model_path: str, data_config: str, output_dir: str = "inference_results"):
        """
        初始化优化器

        Args:
            model_path: 模型权重路径
            data_config: 数据集配置文件
            output_dir: 输出目录
        """
        self.model_path = Path(model_path)
        self.data_config = Path(data_config)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # 加载模型
        print(f"加载模型: {self.model_path}")
        self.model = YOLO(str(self.model_path))

        # 加载数据配置
        with open(self.data_config, 'r') as f:
            self.data_cfg = yaml.safe_load(f)

        self.results = []

    def run_inference(
        self,
        conf_threshold: float,
        iou_threshold: float,
        device: str = "0"
    ) -> Dict:
        """
        运行推理并评估

        Args:
            conf_threshold: 置信度阈值 (0.0-1.0)
            iou_threshold: NMS IOU阈值 (0.0-1.0)
            device: 设备 (0=GPU, cpu=CPU)

        Returns:
            评估结果字典
        """
        print(f"\n{'='*80}")
        print(f"测试配置: conf={conf_threshold:.3f}, iou={iou_threshold:.3f}")
        print(f"{'='*80}")

        try:
            # 在验证集上运行评估
            results = self.model.val(
                data=str(self.data_config),
                conf=conf_threshold,
                iou=iou_threshold,
                device=device,
                verbose=False,
                plots=False
            )

            # 提取关键指标
            metrics = {
                'conf_threshold': conf_threshold,
                'iou_threshold': iou_threshold,
                'precision': float(results.box.mp),  # mAP50
                'recall': float(results.box.mr),     # recall
                'mAP50': float(results.box.map50),
                'mAP50_95': float(results.box.map),
                'status': 'success'
            }

            print(f"✅ 结果:")
            print(f"   精确率: {metrics['precision']:.4f}")
            print(f"   召回率: {metrics['recall']:.4f}")
            print(f"   mAP50: {metrics['mAP50']:.4f}")
            print(f"   mAP50-95: {metrics['mAP50_95']:.4f}")

            return metrics

        except Exception as e:
            print(f"❌ 评估失败: {e}")
            return {
                'conf_threshold': conf_threshold,
                'iou_threshold': iou_threshold,
                'status': 'failed',
                'error': str(e)
            }

    def optimize_thresholds(
        self,
        conf_range: Tuple[float, float] = (0.25, 0.75),
        conf_step: float = 0.05,
        iou_range: Tuple[float, float] = (0.4, 0.7),
        iou_step: float = 0.1,
        device: str = "0"
    ):
        """
        网格搜索最优阈值组合

        Args:
            conf_range: 置信度范围 (min, max)
            conf_step: 置信度步长
            iou_range: IOU范围 (min, max)
            iou_step: IOU步长
            device: 设备
        """
        conf_values = np.arange(conf_range[0], conf_range[1] + conf_step, conf_step)
        iou_values = np.arange(iou_range[0], iou_range[1] + iou_step, iou_step)

        total_tests = len(conf_values) * len(iou_values)
        print(f"\n开始网格搜索: {total_tests} 个配置组合")
        print(f"置信度范围: {conf_range[0]:.2f}-{conf_range[1]:.2f} (步长{conf_step})")
        print(f"IOU范围: {iou_range[0]:.2f}-{iou_range[1]:.2f} (步长{iou_step})")

        for i, conf in enumerate(conf_values, 1):
            for j, iou in enumerate(iou_values, 1):
                test_num = (i - 1) * len(iou_values) + j
                print(f"\n进度: [{test_num}/{total_tests}]")

                result = self.run_inference(conf, iou, device)
                self.results.append(result)

                # 保存中间结果
                self.save_results()

    def save_results(self):
        """保存结果到CSV和JSON"""
        # 转换为DataFrame
        df = pd.DataFrame(self.results)

        # 只保留成功的结果
        df_success = df[df['status'] == 'success'].copy()

        if len(df_success) > 0:
            # 按召回率排序
            df_success = df_success.sort_values('recall', ascending=False)

            # 保存CSV
            csv_file = self.output_dir / "threshold_optimization.csv"
            df_success.to_csv(csv_file, index=False)
            print(f"\n✅ 结果已保存: {csv_file}")

            # 保存JSON
            json_file = self.output_dir / "threshold_optimization.json"
            with open(json_file, 'w') as f:
                json.dump(self.results, f, indent=2)

    def generate_report(self):
        """生成优化报告"""
        df = pd.DataFrame(self.results)
        df_success = df[df['status'] == 'success'].copy()

        if len(df_success) == 0:
            print("没有成功的评估结果")
            return

        # 按召回率排序
        df_success = df_success.sort_values('recall', ascending=False)

        report_file = self.output_dir / "OPTIMIZATION_REPORT.md"

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 推理阈值优化报告\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("## 优化目标\n\n")
            f.write("- 提升召回率（当前72% → 目标75%+）\n")
            f.write("- 保持精确率（目标70%+）\n")
            f.write("- 找到最优的置信度和NMS阈值组合\n\n")

            f.write("## 测试结果（按召回率排序）\n\n")
            f.write("| 排名 | 置信度 | NMS IOU | 精确率 | 召回率 | mAP50 | mAP50-95 |\n")
            f.write("|------|--------|---------|--------|--------|-------|----------|\n")

            for i, row in enumerate(df_success.itertuples(), 1):
                f.write(f"| {i} | {row.conf_threshold:.3f} | {row.iou_threshold:.3f} | "
                       f"{row.precision:.4f} | {row.recall:.4f} | {row.mAP50:.4f} | "
                       f"{row.mAP50_95:.4f} |\n")

            f.write("\n## 最佳配置推荐\n\n")
            best = df_success.iloc[0]
            f.write(f"**置信度阈值**: {best['conf_threshold']:.3f}\n\n")
            f.write(f"**NMS IOU阈值**: {best['iou_threshold']:.3f}\n\n")
            f.write(f"**性能指标**:\n")
            f.write(f"- 精确率: {best['precision']:.4f}\n")
            f.write(f"- 召回率: {best['recall']:.4f}\n")
            f.write(f"- mAP50: {best['mAP50']:.4f}\n")
            f.write(f"- mAP50-95: {best['mAP50_95']:.4f}\n\n")

            f.write("## 部署建议\n\n")
            f.write("### 推理配置\n\n")
            f.write("```yaml\n")
            f.write("inference:\n")
            f.write(f"  confidence_threshold: {best['conf_threshold']:.3f}\n")
            f.write(f"  iou_threshold: {best['iou_threshold']:.3f}\n")
            f.write("  device: 0  # GPU设备\n")
            f.write("```\n\n")

            f.write("### 多帧碰撞检测配置\n\n")
            f.write("```yaml\n")
            f.write("collision_detection:\n")
            f.write("  time_window: 2.0  # 轨迹分析时间窗口（秒）\n")
            f.write("  distance_threshold: 1.5  # 碰撞距离阈值（像素）\n")
            f.write("  velocity_threshold: 0.5  # 最小速度阈值（m/s）\n")
            f.write("  collision_confidence_threshold: 0.8  # 碰撞置信度阈值\n")
            f.write("```\n\n")

            f.write("## 后处理流程\n\n")
            f.write("1. **YOLO检测**: 使用优化的置信度和NMS阈值\n")
            f.write("2. **多帧跟踪**: 跨帧追踪对象，建立轨迹\n")
            f.write("3. **碰撞检测**: 基于轨迹和速度检测碰撞\n")
            f.write("4. **严重程度分类**: 根据对象类型和相对速度分类\n")
            f.write("5. **通知去重**: 使用Redis防止重复告警\n\n")

            f.write("## 关键参数说明\n\n")
            f.write("### 置信度阈值 (confidence_threshold)\n")
            f.write("- **作用**: 过滤低置信度检测\n")
            f.write("- **降低阈值**: 增加检测数量，提升召回率，但可能增加误报\n")
            f.write("- **推荐范围**: 0.25-0.5（对于安全关键应用）\n\n")

            f.write("### NMS IOU阈值 (iou_threshold)\n")
            f.write("- **作用**: 非极大值抑制，去除重复检测\n")
            f.write("- **降低阈值**: 保留更多检测，提升召回率\n")
            f.write("- **推荐范围**: 0.4-0.6\n\n")

            f.write("### 多帧碰撞检测\n")
            f.write("- **优势**: 利用时间信息过滤误报\n")
            f.write("- **要求**: 对象需要在至少2帧中被检测到\n")
            f.write("- **效果**: 显著降低误报率，同时保持高召回率\n\n")

        print(f"\n📄 优化报告已生成: {report_file}")


def main():
    parser = argparse.ArgumentParser(description='推理阈值优化')
    parser.add_argument('--model', type=str, required=True,
                       help='模型权重路径')
    parser.add_argument('--data', type=str, default='configs/forklift.yaml',
                       help='数据集配置文件')
    parser.add_argument('--output', type=str, default='inference_results',
                       help='输出目录')
    parser.add_argument('--conf-min', type=float, default=0.25,
                       help='置信度最小值')
    parser.add_argument('--conf-max', type=float, default=0.75,
                       help='置信度最大值')
    parser.add_argument('--conf-step', type=float, default=0.05,
                       help='置信度步长')
    parser.add_argument('--iou-min', type=float, default=0.4,
                       help='IOU最小值')
    parser.add_argument('--iou-max', type=float, default=0.7,
                       help='IOU最大值')
    parser.add_argument('--iou-step', type=float, default=0.1,
                       help='IOU步长')
    parser.add_argument('--device', type=str, default='0',
                       help='设备 (0=GPU, cpu=CPU)')

    args = parser.parse_args()

    # 创建优化器
    optimizer = InferenceOptimizer(
        model_path=args.model,
        data_config=args.data,
        output_dir=args.output
    )

    # 运行网格搜索
    optimizer.optimize_thresholds(
        conf_range=(args.conf_min, args.conf_max),
        conf_step=args.conf_step,
        iou_range=(args.iou_min, args.iou_max),
        iou_step=args.iou_step,
        device=args.device
    )

    # 生成报告
    optimizer.generate_report()

    print("\n" + "="*80)
    print("优化完成！")
    print(f"结果保存在: {optimizer.output_dir}")
    print("="*80)


if __name__ == '__main__':
    main()
