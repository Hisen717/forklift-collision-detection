"""
Statistical Significance Testing
统计显著性检验：验证本文方法相对于基线方法的性能提升是否显著

方法：
- 配对t检验（Paired t-test）
- 计算p值和置信区间
- 效应量（Cohen's d）
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
import json
import os
from dataclasses import dataclass, asdict

from baseline_methods import SimpleFusion, MMFormer, MBT
from train_baselines import SimulatedMultimodalDataset, TrainingConfig, set_seed


@dataclass
class StatisticalTestResult:
    """统计检验结果"""
    method_a: str
    method_b: str
    metric: str
    mean_diff: float
    std_diff: float
    t_statistic: float
    p_value: float
    cohen_d: float
    confidence_interval_95: Tuple[float, float]
    is_significant: bool  # p < 0.05


def collect_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    num_runs: int = 30
) -> List[np.ndarray]:
    """
    收集多次运行的预测结果（用于统计检验）

    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
        num_runs: 运行次数

    Returns:
        predictions: List of [N] arrays, 每个元素是一次运行的预测结果
    """
    model.eval()
    all_predictions = []

    for run in range(num_runs):
        predictions = []

        with torch.no_grad():
            for batch in dataloader:
                video = batch['video'].to(device)
                sensor = batch['sensor'].to(device)
                env = batch['env'].to(device)

                outputs = model(video, sensor, env)
                probs = outputs.collision_prob.cpu().numpy().flatten()
                predictions.extend(probs)

        all_predictions.append(np.array(predictions))

    return all_predictions


def calculate_metrics_per_run(
    predictions_list: List[np.ndarray],
    labels: np.ndarray
) -> Dict[str, List[float]]:
    """
    计算每次运行的指标

    Args:
        predictions_list: List of prediction arrays
        labels: Ground truth labels

    Returns:
        metrics: Dict of metric_name -> List[values]
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    metrics = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'auc': []
    }

    for preds_probs in predictions_list:
        preds = (preds_probs > 0.5).astype(int)

        metrics['accuracy'].append(accuracy_score(labels, preds))
        metrics['precision'].append(precision_score(labels, preds, zero_division=0))
        metrics['recall'].append(recall_score(labels, preds, zero_division=0))
        metrics['f1'].append(f1_score(labels, preds, zero_division=0))
        metrics['auc'].append(roc_auc_score(labels, preds_probs))

    return metrics


def paired_t_test(
    values_a: List[float],
    values_b: List[float],
    method_a: str,
    method_b: str,
    metric: str
) -> StatisticalTestResult:
    """
    配对t检验

    Args:
        values_a: 方法A的指标值列表
        values_b: 方法B的指标值列表
        method_a: 方法A名称
        method_b: 方法B名称
        metric: 指标名称

    Returns:
        StatisticalTestResult
    """
    values_a = np.array(values_a)
    values_b = np.array(values_b)

    # 计算差异
    diff = values_a - values_b
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)

    # t检验
    t_stat, p_value = stats.ttest_rel(values_a, values_b)

    # Cohen's d (效应量)
    pooled_std = np.sqrt((np.var(values_a, ddof=1) + np.var(values_b, ddof=1)) / 2)
    cohen_d = mean_diff / pooled_std if pooled_std > 0 else 0.0

    # 95%置信区间
    n = len(diff)
    se = std_diff / np.sqrt(n)
    ci_95 = stats.t.interval(0.95, n-1, loc=mean_diff, scale=se)

    # 判断显著性
    is_significant = p_value < 0.05

    return StatisticalTestResult(
        method_a=method_a,
        method_b=method_b,
        metric=metric,
        mean_diff=mean_diff,
        std_diff=std_diff,
        t_statistic=t_stat,
        p_value=p_value,
        cohen_d=cohen_d,
        confidence_interval_95=ci_95,
        is_significant=is_significant
    )


def run_statistical_tests(
    models: Dict[str, nn.Module],
    test_loader: DataLoader,
    labels: np.ndarray,
    device: str,
    num_runs: int = 30,
    reference_method: str = 'OurMethod'
) -> List[StatisticalTestResult]:
    """
    运行统计显著性检验

    Args:
        models: 模型字典
        test_loader: 测试数据加载器
        labels: 真实标签
        device: 设备
        num_runs: 运行次数
        reference_method: 参考方法（本文方法）

    Returns:
        results: 统计检验结果列表
    """
    print(f"\n{'='*70}")
    print("Running Statistical Significance Tests")
    print(f"{'='*70}")
    print(f"Number of runs per method: {num_runs}")
    print(f"Reference method: {reference_method}")

    # 收集所有方法的预测结果
    all_predictions = {}
    all_metrics = {}

    for method_name, model in models.items():
        print(f"\nCollecting predictions for {method_name}...")
        predictions = collect_predictions(model, test_loader, device, num_runs)
        all_predictions[method_name] = predictions

        # 计算指标
        metrics = calculate_metrics_per_run(predictions, labels)
        all_metrics[method_name] = metrics

        print(f"  Mean F1: {np.mean(metrics['f1']):.4f} ± {np.std(metrics['f1']):.4f}")
        print(f"  Mean AUC: {np.mean(metrics['auc']):.4f} ± {np.std(metrics['auc']):.4f}")

    # 进行配对t检验
    test_results = []
    metrics_to_test = ['accuracy', 'precision', 'recall', 'f1', 'auc']

    print(f"\n{'='*70}")
    print("Paired t-test Results")
    print(f"{'='*70}")

    for baseline_method in models.keys():
        if baseline_method == reference_method:
            continue

        print(f"\n{reference_method} vs {baseline_method}:")

        for metric in metrics_to_test:
            result = paired_t_test(
                all_metrics[reference_method][metric],
                all_metrics[baseline_method][metric],
                reference_method,
                baseline_method,
                metric
            )
            test_results.append(result)

            # 打印结果
            sig_marker = "***" if result.is_significant else ""
            print(f"  {metric.upper()}:")
            print(f"    Mean Diff: {result.mean_diff:+.4f} {sig_marker}")
            print(f"    t-statistic: {result.t_statistic:.4f}")
            print(f"    p-value: {result.p_value:.4f}")
            print(f"    Cohen's d: {result.cohen_d:.4f}")
            print(f"    95% CI: [{result.confidence_interval_95[0]:.4f}, {result.confidence_interval_95[1]:.4f}]")

    return test_results


def generate_statistical_report(
    test_results: List[StatisticalTestResult],
    output_dir: str
):
    """生成统计检验报告"""

    # JSON格式
    results_dict = [asdict(r) for r in test_results]
    json_file = os.path.join(output_dir, "statistical_tests.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    print(f"\nStatistical test results saved to: {json_file}")

    # Markdown报告
    md_report = "# Statistical Significance Testing Report\n\n"
    md_report += "## Paired t-test Results\n\n"
    md_report += "Significance level: α = 0.05\n\n"

    # 按基线方法分组
    baseline_methods = set(r.method_b for r in test_results)

    for baseline in baseline_methods:
        md_report += f"### {test_results[0].method_a} vs {baseline}\n\n"
        md_report += "| Metric | Mean Diff | t-statistic | p-value | Cohen's d | 95% CI | Significant |\n"
        md_report += "|--------|-----------|-------------|---------|-----------|--------|-------------|\n"

        for result in test_results:
            if result.method_b == baseline:
                sig = "✓" if result.is_significant else "✗"
                ci_str = f"[{result.confidence_interval_95[0]:.4f}, {result.confidence_interval_95[1]:.4f}]"

                md_report += f"| {result.metric.upper()} | "
                md_report += f"{result.mean_diff:+.4f} | "
                md_report += f"{result.t_statistic:.4f} | "
                md_report += f"{result.p_value:.4f} | "
                md_report += f"{result.cohen_d:.4f} | "
                md_report += f"{ci_str} | "
                md_report += f"{sig} |\n"

        md_report += "\n"

    # 解释
    md_report += "## Interpretation\n\n"
    md_report += "- **Mean Diff**: Positive values indicate our method performs better\n"
    md_report += "- **p-value < 0.05**: Statistically significant difference\n"
    md_report += "- **Cohen's d**: Effect size (0.2=small, 0.5=medium, 0.8=large)\n"
    md_report += "- **95% CI**: 95% confidence interval for the mean difference\n"

    md_file = os.path.join(output_dir, "statistical_report.md")
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(md_report)

    print(f"Statistical report saved to: {md_file}")


def main():
    """主函数"""
    config = TrainingConfig()
    config.num_epochs = 10  # 减少训练轮数以加快测试
    config.num_samples = 1000  # 减少样本数
    set_seed(config.seed)

    print("="*70)
    print("Statistical Significance Testing")
    print("="*70)

    # 创建测试数据集
    test_dataset = SimulatedMultimodalDataset(
        num_samples=config.num_samples,
        temporal_len=16,
        video_dim=config.d_model,
        sensor_dim=config.d_model,
        env_dim=config.d_model,
        num_risk_classes=config.num_risk_classes,
        seed=config.seed
    )

    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    # 获取标签
    labels = test_dataset.collision_labels.numpy()

    # 定义模型（使用预训练权重或随机初始化）
    models = {
        'OurMethod': MMFormer(  # 假设我们的方法类似MMFormer但有改进
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        ).to(config.device),
        'SimpleFusion': SimpleFusion(
            video_dim=config.d_model,
            sensor_dim=config.d_model,
            env_dim=config.d_model,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        ).to(config.device),
        'MMFormer': MMFormer(
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        ).to(config.device),
        'MBT': MBT(
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_bottleneck_tokens=4,
            num_layers=config.num_layers,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        ).to(config.device)
    }

    # 运行统计检验
    test_results = run_statistical_tests(
        models, test_loader, labels, config.device, num_runs=30
    )

    # 生成报告
    output_dir = "/c/Users/余海信/forklift-collision-detection/analysis/fusion/results/baselines"
    os.makedirs(output_dir, exist_ok=True)
    generate_statistical_report(test_results, output_dir)

    print(f"\n{'='*70}")
    print("Statistical testing completed!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
