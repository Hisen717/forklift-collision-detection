"""
实验结果可视化模块
生成混淆矩阵、ROC曲线、PR曲线等可视化图表
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ExperimentVisualizer:
    """实验结果可视化器"""

    def __init__(self, output_dir: str = './visualizations'):
        """
        初始化可视化器

        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str],
        save_path: Optional[str] = None,
        normalize: bool = True
    ):
        """
        绘制混淆矩阵

        Args:
            cm: 混淆矩阵
            class_names: 类别名称
            save_path: 保存路径
            normalize: 是否归一化
        """
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        plt.figure(figsize=(20, 16))
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': '比例' if normalize else '数量'}
        )
        plt.title('混淆矩阵', fontsize=16, pad=20)
        plt.ylabel('真实标签', fontsize=14)
        plt.xlabel('预测标签', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"混淆矩阵已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_roc_curves(
        self,
        roc_data: Dict,
        save_path: Optional[str] = None,
        show_all_classes: bool = False
    ):
        """
        绘制ROC曲线

        Args:
            roc_data: ROC数据字典
            save_path: 保存路径
            show_all_classes: 是否显示所有类别
        """
        plt.figure(figsize=(12, 10))

        # 绘制宏平均ROC
        if 'macro' in roc_data:
            macro = roc_data['macro']
            plt.plot(
                macro['fpr'],
                macro['tpr'],
                label=f"宏平均 (AUC = {macro['auc']:.3f})",
                linewidth=3,
                color='navy'
            )

        # 绘制各类别ROC
        if show_all_classes:
            colors = plt.cm.rainbow(np.linspace(0, 1, len(roc_data) - 1))
            for (class_name, data), color in zip(roc_data.items(), colors):
                if class_name == 'macro':
                    continue
                plt.plot(
                    data['fpr'],
                    data['tpr'],
                    label=f"{class_name} (AUC = {data['auc']:.3f})",
                    linewidth=1,
                    alpha=0.7,
                    color=color
                )

        # 绘制对角线
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='随机分类器')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率 (FPR)', fontsize=12)
        plt.ylabel('真阳性率 (TPR)', fontsize=12)
        plt.title('ROC曲线', fontsize=14)
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC曲线已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_pr_curves(
        self,
        pr_data: Dict,
        save_path: Optional[str] = None,
        show_all_classes: bool = False
    ):
        """
        绘制PR曲线

        Args:
            pr_data: PR数据字典
            save_path: 保存路径
            show_all_classes: 是否显示所有类别
        """
        plt.figure(figsize=(12, 10))

        if show_all_classes:
            colors = plt.cm.rainbow(np.linspace(0, 1, len(pr_data)))
            for (class_name, data), color in zip(pr_data.items(), colors):
                plt.plot(
                    data['recall'],
                    data['precision'],
                    label=f"{class_name} (AP = {data['average_precision']:.3f})",
                    linewidth=2,
                    alpha=0.7,
                    color=color
                )
        else:
            # 只显示平均AP最高的前10个类别
            sorted_classes = sorted(
                pr_data.items(),
                key=lambda x: x[1]['average_precision'],
                reverse=True
            )[:10]

            colors = plt.cm.rainbow(np.linspace(0, 1, len(sorted_classes)))
            for (class_name, data), color in zip(sorted_classes, colors):
                plt.plot(
                    data['recall'],
                    data['precision'],
                    label=f"{class_name} (AP = {data['average_precision']:.3f})",
                    linewidth=2,
                    alpha=0.7,
                    color=color
                )

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('召回率 (Recall)', fontsize=12)
        plt.ylabel('精确率 (Precision)', fontsize=12)
        plt.title('精确率-召回率曲线', fontsize=14)
        plt.legend(loc='best', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"PR曲线已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_classification_report(
        self,
        report: Dict,
        save_path: Optional[str] = None
    ):
        """
        绘制分类报告热图

        Args:
            report: 分类报告字典
            save_path: 保存路径
        """
        # 提取类别指标
        classes = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        metrics = ['precision', 'recall', 'f1-score']

        data = []
        for cls in classes:
            if cls in report:
                data.append([
                    report[cls]['precision'],
                    report[cls]['recall'],
                    report[cls]['f1-score']
                ])

        data = np.array(data)

        plt.figure(figsize=(10, max(8, len(classes) * 0.4)))
        sns.heatmap(
            data,
            annot=True,
            fmt='.3f',
            cmap='YlGnBu',
            xticklabels=metrics,
            yticklabels=classes,
            vmin=0,
            vmax=1,
            cbar_kws={'label': '分数'}
        )
        plt.title('分类报告', fontsize=14, pad=20)
        plt.xlabel('指标', fontsize=12)
        plt.ylabel('类别', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"分类报告已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_ablation_comparison(
        self,
        ablation_results: List,
        save_path: Optional[str] = None
    ):
        """
        绘制消融实验对比图

        Args:
            ablation_results: 消融实验结果列表
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 提取数据
        names = [r.config.name for r in ablation_results]
        accuracies = [r.metrics.accuracy for r in ablation_results]
        f1_scores = [r.metrics.f1_score for r in ablation_results]
        inference_times = [r.metrics.avg_inference_time for r in ablation_results]
        memory_usages = [r.metrics.avg_memory_usage for r in ablation_results]

        # 1. 准确率对比
        ax1 = axes[0, 0]
        bars1 = ax1.barh(names, accuracies, color='skyblue')
        ax1.set_xlabel('准确率', fontsize=12)
        ax1.set_title('准确率对比', fontsize=14)
        ax1.set_xlim([0, 1])
        for i, (bar, acc) in enumerate(zip(bars1, accuracies)):
            ax1.text(acc + 0.01, i, f'{acc:.3f}', va='center', fontsize=10)

        # 2. F1分数对比
        ax2 = axes[0, 1]
        bars2 = ax2.barh(names, f1_scores, color='lightgreen')
        ax2.set_xlabel('F1分数', fontsize=12)
        ax2.set_title('F1分数对比', fontsize=14)
        ax2.set_xlim([0, 1])
        for i, (bar, f1) in enumerate(zip(bars2, f1_scores)):
            ax2.text(f1 + 0.01, i, f'{f1:.3f}', va='center', fontsize=10)

        # 3. 推理时间对比
        ax3 = axes[1, 0]
        bars3 = ax3.barh(names, inference_times, color='salmon')
        ax3.set_xlabel('推理时间 (秒)', fontsize=12)
        ax3.set_title('推理时间对比', fontsize=14)
        # 添加5-15秒要求区域
        ax3.axvspan(5, 15, alpha=0.2, color='green', label='目标范围')
        ax3.legend()
        for i, (bar, time) in enumerate(zip(bars3, inference_times)):
            ax3.text(time + 0.1, i, f'{time:.2f}s', va='center', fontsize=10)

        # 4. 内存使用对比
        ax4 = axes[1, 1]
        bars4 = ax4.barh(names, memory_usages, color='plum')
        ax4.set_xlabel('内存使用 (MB)', fontsize=12)
        ax4.set_title('内存使用对比', fontsize=14)
        for i, (bar, mem) in enumerate(zip(bars4, memory_usages)):
            ax4.text(mem + 5, i, f'{mem:.1f}MB', va='center', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"消融实验对比图已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_benchmark_results(
        self,
        benchmark_results: List,
        save_path: Optional[str] = None
    ):
        """
        绘制基准测试结果

        Args:
            benchmark_results: 基准测试结果列表
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 提取数据
        names = [r.scenario.name for r in benchmark_results]
        latencies = [r.avg_latency for r in benchmark_results]
        fps_values = [r.avg_fps for r in benchmark_results]
        memory_usages = [r.avg_memory_mb for r in benchmark_results]
        meets_req = [r.meets_requirements for r in benchmark_results]

        # 颜色：满足要求为绿色，不满足为红色
        colors = ['green' if m else 'red' for m in meets_req]

        # 1. 延迟对比
        ax1 = axes[0, 0]
        bars1 = ax1.bar(range(len(names)), latencies, color=colors, alpha=0.7)
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(names, rotation=45, ha='right')
        ax1.set_ylabel('延迟 (ms)', fontsize=12)
        ax1.set_title('平均延迟对比', fontsize=14)
        ax1.axhline(y=15000, color='orange', linestyle='--', label='15秒阈值')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)

        # 2. FPS对比
        ax2 = axes[0, 1]
        bars2 = ax2.bar(range(len(names)), fps_values, color=colors, alpha=0.7)
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(names, rotation=45, ha='right')
        ax2.set_ylabel('FPS', fontsize=12)
        ax2.set_title('平均FPS对比', fontsize=14)
        ax2.axhline(y=1, color='orange', linestyle='--', label='最小FPS要求')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        # 3. 内存使用对比
        ax3 = axes[1, 0]
        bars3 = ax3.bar(range(len(names)), memory_usages, color='skyblue', alpha=0.7)
        ax3.set_xticks(range(len(names)))
        ax3.set_xticklabels(names, rotation=45, ha='right')
        ax3.set_ylabel('内存使用 (MB)', fontsize=12)
        ax3.set_title('平均内存使用对比', fontsize=14)
        ax3.grid(axis='y', alpha=0.3)

        # 4. 延迟分布（箱线图）
        ax4 = axes[1, 1]
        # 这里简化显示，实际应该使用详细的延迟分布数据
        p50s = [r.p50_latency for r in benchmark_results]
        p95s = [r.p95_latency for r in benchmark_results]
        p99s = [r.p99_latency for r in benchmark_results]

        x = np.arange(len(names))
        width = 0.25

        ax4.bar(x - width, p50s, width, label='P50', alpha=0.8)
        ax4.bar(x, p95s, width, label='P95', alpha=0.8)
        ax4.bar(x + width, p99s, width, label='P99', alpha=0.8)

        ax4.set_xticks(x)
        ax4.set_xticklabels(names, rotation=45, ha='right')
        ax4.set_ylabel('延迟 (ms)', fontsize=12)
        ax4.set_title('延迟分布 (P50/P95/P99)', fontsize=14)
        ax4.legend()
        ax4.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"基准测试结果图已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_training_curves(
        self,
        train_losses: List[float],
        val_losses: List[float],
        train_accs: List[float],
        val_accs: List[float],
        save_path: Optional[str] = None
    ):
        """
        绘制训练曲线

        Args:
            train_losses: 训练损失
            val_losses: 验证损失
            train_accs: 训练准确率
            val_accs: 验证准确率
            save_path: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        epochs = range(1, len(train_losses) + 1)

        # 损失曲线
        ax1.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
        ax1.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('损失', fontsize=12)
        ax1.set_title('训练和验证损失', fontsize=14)
        ax1.legend()
        ax1.grid(alpha=0.3)

        # 准确率曲线
        ax2.plot(epochs, train_accs, 'b-', label='训练准确率', linewidth=2)
        ax2.plot(epochs, val_accs, 'r-', label='验证准确率', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('准确率', fontsize=12)
        ax2.set_title('训练和验证准确率', fontsize=14)
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"训练曲线已保存到: {save_path}")
        else:
            plt.show()

        plt.close()
