#!/usr/bin/env python3
"""
实验结果分析工具
用于分析批量训练实验的结果，生成可视化报告
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import sys

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ExperimentAnalyzer:
    """实验结果分析器"""

    def __init__(self, results_file: str = "experiments/experiment_results.json"):
        self.results_file = Path(results_file)
        self.output_dir = self.results_file.parent / "analysis"
        self.output_dir.mkdir(exist_ok=True)

        # 加载结果
        with open(self.results_file, 'r', encoding='utf-8') as f:
            self.results = json.load(f)

        # 转换为DataFrame
        self.df = pd.DataFrame([r for r in self.results if r.get('status') == 'completed'])

        if len(self.df) == 0:
            print("❌ 没有成功完成的实验")
            sys.exit(1)

    def plot_recall_comparison(self):
        """绘制召回率对比图"""
        plt.figure(figsize=(12, 6))

        # 按召回率排序
        df_sorted = self.df.sort_values('recall', ascending=True)

        # 绘制水平条形图
        colors = ['#ff6b6b' if r < 0.50 else '#4ecdc4' if r < 0.60 else '#95e1d3'
                 for r in df_sorted['recall']]

        plt.barh(df_sorted['experiment_id'], df_sorted['recall'], color=colors)

        # 添加基线
        baseline = 0.457  # 当前召回率
        plt.axvline(x=baseline, color='red', linestyle='--', linewidth=2, label=f'基线 ({baseline:.3f})')

        # 添加目标线
        target = 0.60
        plt.axvline(x=target, color='green', linestyle='--', linewidth=2, label=f'目标 ({target:.3f})')

        plt.xlabel('召回率 (Recall)', fontsize=12)
        plt.ylabel('实验ID', fontsize=12)
        plt.title('召回率对比 - 10个实验配置', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()

        output_file = self.output_dir / "recall_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ 召回率对比图已保存: {output_file}")
        plt.close()

    def plot_map_comparison(self):
        """绘制mAP对比图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # 按mAP50排序
        df_sorted = self.df.sort_values('mAP50', ascending=True)

        # mAP50
        colors1 = ['#ff6b6b' if m < 0.50 else '#4ecdc4' if m < 0.60 else '#95e1d3'
                  for m in df_sorted['mAP50']]
        ax1.barh(df_sorted['experiment_id'], df_sorted['mAP50'], color=colors1)
        ax1.axvline(x=0.527, color='red', linestyle='--', linewidth=2, label='基线 (0.527)')
        ax1.axvline(x=0.65, color='green', linestyle='--', linewidth=2, label='目标 (0.65)')
        ax1.set_xlabel('mAP@0.5', fontsize=12)
        ax1.set_ylabel('实验ID', fontsize=12)
        ax1.set_title('mAP@0.5 对比', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(axis='x', alpha=0.3)

        # mAP50-95
        df_sorted2 = self.df.sort_values('mAP50_95', ascending=True)
        colors2 = ['#ff6b6b' if m < 0.45 else '#4ecdc4' if m < 0.50 else '#95e1d3'
                  for m in df_sorted2['mAP50_95']]
        ax2.barh(df_sorted2['experiment_id'], df_sorted2['mAP50_95'], color=colors2)
        ax2.axvline(x=0.400, color='red', linestyle='--', linewidth=2, label='基线 (0.400)')
        ax2.axvline(x=0.50, color='green', linestyle='--', linewidth=2, label='目标 (0.50)')
        ax2.set_xlabel('mAP@0.5:0.95', fontsize=12)
        ax2.set_ylabel('实验ID', fontsize=12)
        ax2.set_title('mAP@0.5:0.95 对比', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        output_file = self.output_dir / "map_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ mAP对比图已保存: {output_file}")
        plt.close()

    def plot_precision_recall_scatter(self):
        """绘制精确率-召回率散点图"""
        plt.figure(figsize=(10, 8))

        # 绘制散点
        scatter = plt.scatter(self.df['recall'], self.df['precision'],
                            s=self.df['mAP50_95'] * 1000,  # 大小表示mAP50-95
                            c=self.df['training_time_hours'],  # 颜色表示训练时长
                            cmap='viridis', alpha=0.6, edgecolors='black', linewidth=1.5)

        # 添加标签
        for _, row in self.df.iterrows():
            plt.annotate(row['experiment_id'].replace('exp', '').split('_')[0],
                        (row['recall'], row['precision']),
                        fontsize=9, ha='center')

        # 添加基线点
        plt.scatter([0.457], [0.982], s=200, c='red', marker='*',
                   edgecolors='black', linewidth=2, label='基线', zorder=5)

        # 添加目标区域
        plt.axvline(x=0.60, color='green', linestyle='--', alpha=0.5, label='召回率目标')
        plt.axhline(y=0.90, color='blue', linestyle='--', alpha=0.5, label='精确率目标')

        plt.xlabel('召回率 (Recall)', fontsize=12)
        plt.ylabel('精确率 (Precision)', fontsize=12)
        plt.title('精确率 vs 召回率\n(气泡大小=mAP50-95, 颜色=训练时长)',
                 fontsize=14, fontweight='bold')
        plt.colorbar(scatter, label='训练时长 (小时)')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        output_file = self.output_dir / "precision_recall_scatter.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ 精确率-召回率散点图已保存: {output_file}")
        plt.close()

    def plot_model_comparison(self):
        """绘制不同模型大小的对比"""
        # 按模型分组
        model_stats = self.df.groupby('model').agg({
            'recall': 'mean',
            'precision': 'mean',
            'mAP50': 'mean',
            'mAP50_95': 'mean',
            'training_time_hours': 'mean'
        }).reset_index()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 召回率
        axes[0, 0].bar(model_stats['model'], model_stats['recall'], color='#4ecdc4')
        axes[0, 0].axhline(y=0.457, color='red', linestyle='--', label='基线')
        axes[0, 0].set_ylabel('召回率', fontsize=11)
        axes[0, 0].set_title('平均召回率', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(axis='y', alpha=0.3)

        # mAP50-95
        axes[0, 1].bar(model_stats['model'], model_stats['mAP50_95'], color='#95e1d3')
        axes[0, 1].axhline(y=0.400, color='red', linestyle='--', label='基线')
        axes[0, 1].set_ylabel('mAP@0.5:0.95', fontsize=11)
        axes[0, 1].set_title('平均mAP@0.5:0.95', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(axis='y', alpha=0.3)

        # 精确率
        axes[1, 0].bar(model_stats['model'], model_stats['precision'], color='#ffe66d')
        axes[1, 0].axhline(y=0.982, color='red', linestyle='--', label='基线')
        axes[1, 0].set_ylabel('精确率', fontsize=11)
        axes[1, 0].set_title('平均精确率', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(axis='y', alpha=0.3)

        # 训练时长
        axes[1, 1].bar(model_stats['model'], model_stats['training_time_hours'], color='#ff6b6b')
        axes[1, 1].set_ylabel('训练时长 (小时)', fontsize=11)
        axes[1, 1].set_title('平均训练时长', fontsize=12, fontweight='bold')
        axes[1, 1].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        output_file = self.output_dir / "model_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ 模型对比图已保存: {output_file}")
        plt.close()

    def plot_improvement_heatmap(self):
        """绘制改进热力图"""
        # 计算相对基线的改进
        baseline_recall = 0.457
        baseline_map = 0.400

        improvement_data = []
        for _, row in self.df.iterrows():
            improvement_data.append({
                'experiment': row['experiment_id'].replace('_', '\n'),
                'recall_improvement': (row['recall'] - baseline_recall) / baseline_recall * 100,
                'map_improvement': (row['mAP50_95'] - baseline_map) / baseline_map * 100,
            })

        df_improvement = pd.DataFrame(improvement_data)

        plt.figure(figsize=(12, 6))
        data_matrix = df_improvement[['recall_improvement', 'map_improvement']].T
        data_matrix.columns = df_improvement['experiment']

        sns.heatmap(data_matrix, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                   cbar_kws={'label': '改进百分比 (%)'}, linewidths=0.5)

        plt.ylabel('指标', fontsize=12)
        plt.xlabel('实验', fontsize=12)
        plt.title('相对基线的改进百分比\n(绿色=改进, 红色=退化)', fontsize=14, fontweight='bold')
        plt.yticks([0.5, 1.5], ['召回率改进%', 'mAP50-95改进%'], rotation=0)
        plt.tight_layout()

        output_file = self.output_dir / "improvement_heatmap.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ 改进热力图已保存: {output_file}")
        plt.close()

    def generate_summary_table(self):
        """生成汇总表格"""
        # 选择关键列
        summary = self.df[[
            'experiment_id', 'description', 'model',
            'recall', 'precision', 'mAP50', 'mAP50_95',
            'training_time_hours'
        ]].copy()

        # 计算改进
        summary['recall_improvement'] = ((summary['recall'] - 0.457) / 0.457 * 100).round(1)
        summary['map_improvement'] = ((summary['mAP50_95'] - 0.400) / 0.400 * 100).round(1)

        # 排序
        summary = summary.sort_values('recall', ascending=False)

        # 保存
        output_file = self.output_dir / "summary_table.csv"
        summary.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"✅ 汇总表格已保存: {output_file}")

        return summary

    def print_top_performers(self):
        """打印最佳表现者"""
        print("\n" + "=" * 80)
        print("🏆 最佳表现实验")
        print("=" * 80)

        # 召回率最高
        best_recall = self.df.loc[self.df['recall'].idxmax()]
        print(f"\n📈 召回率最高: {best_recall['experiment_id']}")
        print(f"   描述: {best_recall['description']}")
        print(f"   召回率: {best_recall['recall']:.4f} (提升 {(best_recall['recall']-0.457)/0.457*100:.1f}%)")
        print(f"   mAP50-95: {best_recall['mAP50_95']:.4f}")
        print(f"   权重: {best_recall['weights_path']}")

        # mAP最高
        best_map = self.df.loc[self.df['mAP50_95'].idxmax()]
        print(f"\n🎯 mAP50-95最高: {best_map['experiment_id']}")
        print(f"   描述: {best_map['description']}")
        print(f"   mAP50-95: {best_map['mAP50_95']:.4f} (提升 {(best_map['mAP50_95']-0.400)/0.400*100:.1f}%)")
        print(f"   召回率: {best_map['recall']:.4f}")
        print(f"   权重: {best_map['weights_path']}")

        # F1最高
        self.df['f1'] = 2 * (self.df['precision'] * self.df['recall']) / (self.df['precision'] + self.df['recall'])
        best_f1 = self.df.loc[self.df['f1'].idxmax()]
        print(f"\n⚖️  F1-Score最高: {best_f1['experiment_id']}")
        print(f"   描述: {best_f1['description']}")
        print(f"   F1-Score: {best_f1['f1']:.4f}")
        print(f"   召回率: {best_f1['recall']:.4f}")
        print(f"   精确率: {best_f1['precision']:.4f}")
        print(f"   权重: {best_f1['weights_path']}")

    def run_all_analysis(self):
        """运行所有分析"""
        print("\n" + "=" * 80)
        print("开始分析实验结果...")
        print("=" * 80)

        # 生成图表
        self.plot_recall_comparison()
        self.plot_map_comparison()
        self.plot_precision_recall_scatter()
        self.plot_model_comparison()
        self.plot_improvement_heatmap()

        # 生成表格
        summary = self.generate_summary_table()

        # 打印最佳表现
        self.print_top_performers()

        print("\n" + "=" * 80)
        print(f"✅ 分析完成！所有图表已保存到: {self.output_dir}")
        print("=" * 80)


def main():
    import argparse

    parser = argparse.ArgumentParser(description='分析批量训练实验结果')
    parser.add_argument('--results', type=str, default='experiments/experiment_results.json',
                       help='实验结果JSON文件路径')

    args = parser.parse_args()

    # 检查文件存在
    if not Path(args.results).exists():
        print(f"❌ 结果文件不存在: {args.results}")
        print("请先运行批量训练: python run_experiments.py")
        sys.exit(1)

    # 运行分析
    analyzer = ExperimentAnalyzer(results_file=args.results)
    analyzer.run_all_analysis()


if __name__ == '__main__':
    main()
