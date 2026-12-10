"""
数据可视化和统计分析报告生成
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def load_results():
    """加载实验结果"""
    results_dir = './sensor_analysis/results/cross_validation'

    with open(os.path.join(results_dir, 'cross_validation_results.json'), 'r') as f:
        cv_results = json.load(f)

    with open(os.path.join(results_dir, 'multi_seed_results.json'), 'r') as f:
        seed_results = json.load(f)

    return cv_results, seed_results


def plot_cross_validation_metrics(cv_results, output_dir):
    """绘制交叉验证指标"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('5-Fold Cross Validation Results', fontsize=16, fontweight='bold')

    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']

    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 3, idx % 3]

        # 提取每折的指标值
        values = [fold['val_metrics'][metric] for fold in cv_results['fold_results']]
        folds = [f"Fold {i+1}" for i in range(len(values))]

        # 绘制柱状图
        bars = ax.bar(folds, values, color='steelblue', alpha=0.7, edgecolor='black')

        # 添加均值线
        mean_val = np.mean(values)
        ax.axhline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.4f}')

        # 添加数值标签
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        ax.set_ylabel(name, fontsize=12)
        ax.set_ylim([0, 1.1])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    # 隐藏最后一个子图
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cross_validation_metrics.png'), dpi=300, bbox_inches='tight')
    print(f"已保存: cross_validation_metrics.png")
    plt.close()


def plot_multi_seed_comparison(seed_results, output_dir):
    """绘制多随机种子对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Multi-Seed Experiment Results', fontsize=16, fontweight='bold')

    metrics = ['accuracy', 'f1', 'auc']
    metric_names = ['Accuracy', 'F1-Score', 'AUC']
    colors = ['steelblue', 'orange', 'green']

    # 左图：箱线图
    ax1 = axes[0]
    data_to_plot = []
    for metric in metrics:
        values = [seed['val_metrics'][metric] for seed in seed_results['seed_results']]
        data_to_plot.append(values)

    bp = ax1.boxplot(data_to_plot, labels=metric_names, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('Distribution Across Seeds', fontsize=13)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, 1.1])

    # 右图：折线图
    ax2 = axes[1]
    seeds = [seed['seed'] for seed in seed_results['seed_results']]

    for metric, name, color in zip(metrics, metric_names, colors):
        values = [seed['val_metrics'][metric] for seed in seed_results['seed_results']]
        ax2.plot(seeds, values, marker='o', label=name, color=color, linewidth=2, markersize=8)

    ax2.set_xlabel('Random Seed', fontsize=12)
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title('Performance Across Seeds', fontsize=13)
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_ylim([0, 1.1])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multi_seed_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"已保存: multi_seed_comparison.png")
    plt.close()


def plot_confusion_matrices(cv_results, output_dir):
    """绘制混淆矩阵"""
    n_folds = len(cv_results['fold_results'])
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Confusion Matrices - 5-Fold Cross Validation', fontsize=16, fontweight='bold')

    for idx, fold in enumerate(cv_results['fold_results']):
        ax = axes[idx // 3, idx % 3]
        cm = np.array(fold['confusion_matrix'])

        # 绘制热图
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Normal', 'Collision'],
                   yticklabels=['Normal', 'Collision'])

        ax.set_title(f"Fold {fold['fold']}", fontsize=12)
        ax.set_ylabel('True Label', fontsize=10)
        ax.set_xlabel('Predicted Label', fontsize=10)

    # 隐藏最后一个子图
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
    print(f"已保存: confusion_matrices.png")
    plt.close()


def plot_statistics_comparison(cv_results, seed_results, output_dir):
    """绘制统计量对比"""
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']

    x = np.arange(len(metrics))
    width = 0.35

    # 交叉验证统计
    cv_means = [cv_results['statistics'][m]['mean'] for m in metrics]
    cv_stds = [cv_results['statistics'][m]['std'] for m in metrics]

    # 多种子统计
    seed_means = [seed_results['statistics'][m]['mean'] for m in metrics]
    seed_stds = [seed_results['statistics'][m]['std'] for m in metrics]

    # 绘制柱状图
    bars1 = ax.bar(x - width/2, cv_means, width, yerr=cv_stds,
                   label='5-Fold CV', color='steelblue', alpha=0.7,
                   capsize=5, error_kw={'linewidth': 2})

    bars2 = ax.bar(x + width/2, seed_means, width, yerr=seed_stds,
                   label='Multi-Seed', color='orange', alpha=0.7,
                   capsize=5, error_kw={'linewidth': 2})

    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Performance Comparison: Cross-Validation vs Multi-Seed', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.1])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'statistics_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"已保存: statistics_comparison.png")
    plt.close()


def generate_statistical_report(cv_results, seed_results, output_dir):
    """生成统计分析报告"""
    report = []
    report.append("="*80)
    report.append("统计分析报告 - IMU碰撞检测")
    report.append("="*80)
    report.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\n数据集大小: {cv_results['dataset_size']} 个窗口")

    # 交叉验证结果
    report.append("\n" + "="*80)
    report.append("1. 5折分层交叉验证结果")
    report.append("="*80)

    for metric, stats in cv_results['statistics'].items():
        report.append(f"\n{metric.upper()}:")
        report.append(f"  均值:     {stats['mean']:.4f}")
        report.append(f"  标准差:   {stats['std']:.4f}")
        report.append(f"  最小值:   {stats['min']:.4f}")
        report.append(f"  最大值:   {stats['max']:.4f}")
        report.append(f"  95% CI:   [{stats['ci_95_lower']:.4f}, {stats['ci_95_upper']:.4f}]")

    # 多随机种子结果
    report.append("\n" + "="*80)
    report.append("2. 多随机种子实验结果 (n=5)")
    report.append("="*80)

    for metric, stats in seed_results['statistics'].items():
        report.append(f"\n{metric.upper()}:")
        report.append(f"  均值:     {stats['mean']:.4f}")
        report.append(f"  标准差:   {stats['std']:.4f}")
        report.append(f"  最小值:   {stats['min']:.4f}")
        report.append(f"  最大值:   {stats['max']:.4f}")
        report.append(f"  95% CI:   [{stats['ci_95_lower']:.4f}, {stats['ci_95_upper']:.4f}]")

    # 关键发现
    report.append("\n" + "="*80)
    report.append("3. 关键发现")
    report.append("="*80)

    cv_acc = cv_results['statistics']['accuracy']['mean']
    cv_f1 = cv_results['statistics']['f1']['mean']
    cv_auc = cv_results['statistics']['auc']['mean']

    report.append(f"\n- 交叉验证平均准确率: {cv_acc:.2%}")
    report.append(f"- 交叉验证平均F1分数: {cv_f1:.4f}")
    report.append(f"- 交叉验证平均AUC: {cv_auc:.4f}")

    report.append(f"\n- 模型在训练集上达到100%准确率，存在过拟合")
    report.append(f"- 验证集性能波动较大，标准差为{cv_results['statistics']['accuracy']['std']:.4f}")
    report.append(f"- 建议增加数据量和正则化以提高泛化能力")

    # 保存报告
    report_text = "\n".join(report)
    with open(os.path.join(output_dir, 'statistical_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"已保存: statistical_report.txt")
    return report_text


def main():
    """主函数"""
    print("="*60)
    print("数据可视化和统计分析报告生成")
    print("="*60)

    # 加载结果
    cv_results, seed_results = load_results()

    # 创建输出目录
    output_dir = './sensor_analysis/results/cross_validation'
    os.makedirs(output_dir, exist_ok=True)

    # 生成可视化
    print("\n生成可视化图表...")
    plot_cross_validation_metrics(cv_results, output_dir)
    plot_multi_seed_comparison(seed_results, output_dir)
    plot_confusion_matrices(cv_results, output_dir)
    plot_statistics_comparison(cv_results, seed_results, output_dir)

    # 生成报告
    print("\n生成统计分析报告...")
    report = generate_statistical_report(cv_results, seed_results, output_dir)

    print("\n" + "="*60)
    print("可视化和报告生成完成！")
    print("="*60)
    print(f"\n输出目录: {output_dir}")
    print("生成的文件:")
    print("  - cross_validation_metrics.png")
    print("  - multi_seed_comparison.png")
    print("  - confusion_matrices.png")
    print("  - statistics_comparison.png")
    print("  - statistical_report.txt")


if __name__ == '__main__':
    main()
