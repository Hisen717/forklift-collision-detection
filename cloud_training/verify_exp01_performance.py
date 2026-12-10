#!/usr/bin/env python3
"""
验证exp01模型的实际性能
测试不同置信度阈值下的Recall和Precision
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("请先安装ultralytics: pip install ultralytics")
    sys.exit(1)


def verify_model_performance(model_path: str, data_config: str, output_file: str = "performance_verification.csv"):
    """
    验证模型在不同置信度阈值下的性能
    """
    print("="*80)
    print("验证exp01模型性能")
    print("="*80)

    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return None

    print(f"✅ 模型文件存在: {model_path}")

    # 加载模型
    try:
        model = YOLO(model_path)
        print(f"✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None

    # 测试不同的置信度阈值
    conf_thresholds = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    results = []

    print(f"\n测试不同置信度阈值...")
    print("-"*80)

    for conf in conf_thresholds:
        try:
            print(f"\n测试 conf={conf:.2f}...")

            # 运行验证
            val_results = model.val(
                data=data_config,
                conf=conf,
                iou=0.6,
                device=0,
                verbose=False,
                plots=False
            )

            # 提取指标
            metrics = {
                'confidence_threshold': conf,
                'precision': float(val_results.box.mp) if hasattr(val_results.box, 'mp') else 0.0,
                'recall': float(val_results.box.mr) if hasattr(val_results.box, 'mr') else 0.0,
                'mAP50': float(val_results.box.map50) if hasattr(val_results.box, 'map50') else 0.0,
                'mAP50_95': float(val_results.box.map) if hasattr(val_results.box, 'map') else 0.0,
            }

            results.append(metrics)

            print(f"  ✅ Precision: {metrics['precision']:.4f}")
            print(f"  ✅ Recall: {metrics['recall']:.4f}")
            print(f"  ✅ mAP50: {metrics['mAP50']:.4f}")
            print(f"  ✅ mAP50-95: {metrics['mAP50_95']:.4f}")

        except Exception as e:
            print(f"  ❌ 评估失败: {e}")
            continue

    # 保存结果
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values('recall', ascending=False)

        output_path = Path(output_file)
        df.to_csv(output_path, index=False)

        print("\n" + "="*80)
        print("验证结果摘要（按Recall排序）")
        print("="*80)
        print(df.to_string(index=False))

        print(f"\n✅ 结果已保存到: {output_path}")

        # 找出Recall最高的配置
        best_idx = df['recall'].idxmax()
        best_config = df.loc[best_idx]

        print("\n" + "="*80)
        print("最佳配置（Recall最高）")
        print("="*80)
        print(f"置信度阈值: {best_config['confidence_threshold']:.2f}")
        print(f"精确率: {best_config['precision']:.4f}")
        print(f"召回率: {best_config['recall']:.4f}")
        print(f"mAP50: {best_config['mAP50']:.4f}")
        print(f"mAP50-95: {best_config['mAP50_95']:.4f}")

        # 检查是否有Recall >= 0.72的配置
        high_recall = df[df['recall'] >= 0.72]
        if len(high_recall) > 0:
            print(f"\n✅ 找到Recall >= 72%的配置:")
            print(high_recall.to_string(index=False))
        else:
            print(f"\n⚠️  没有找到Recall >= 72%的配置")
            print(f"   最高Recall: {df['recall'].max():.4f}")

        return df
    else:
        print("❌ 没有成功的评估结果")
        return None


def main():
    # 模型路径
    model_path = "experiments/exp01_yolov8n_baseline/weights/best.pt"

    # 数据配置
    data_config = "configs/forklift.yaml"

    # 验证模型性能
    results = verify_model_performance(model_path, data_config)

    if results is not None:
        print("\n" + "="*80)
        print("验证完成！")
        print("="*80)
        print("\n关键发现:")
        print(f"- 最高Recall: {results['recall'].max():.4f}")
        print(f"- 对应的置信度: {results.loc[results['recall'].idxmax(), 'confidence_threshold']:.2f}")
        print(f"- 对应的Precision: {results.loc[results['recall'].idxmax(), 'precision']:.4f}")
    else:
        print("\n❌ 验证失败，请检查模型文件和数据配置")


if __name__ == '__main__':
    main()
