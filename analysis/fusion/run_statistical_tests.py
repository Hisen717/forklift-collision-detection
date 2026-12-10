"""
Simple Statistical Significance Tests
简单统计显著性检验：分析已有的实验结果

使用配对t检验比较不同方法的性能
"""

import json
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
import os


def load_results(results_file: str) -> Dict:
    """加载实验结果"""
    with open(results_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def paired_t_test(
    values1: List[float],
    values2: List[float],
    method1: str,
    method2: str,
    metric: str
) -> Tuple[float, float, bool]:
    """
    执行配对t检验

    Returns:
        t_statistic: t统计量
        p_value: p值
        is_significant: 是否显著（p < 0.05）
    """
    t_stat, p_value = stats.ttest_rel(values1, values2)
    is_significant = p_value < 0.05

    mean1 = np.mean(values1)
    mean2 = np.mean(values2)

    print(f"\n{method1} vs {method2} ({metric}):")
    print(f"  {method1}: {mean1:.4f} ± {np.std(values1):.4f}")
    print(f"  {method2}: {mean2:.4f} ± {np.std(values2):.4f}")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_value:.4f}")
    print(f"  Significant: {'YES' if is_significant else 'NO'} (alpha=0.05)")

    if is_significant:
        if mean1 > mean2:
            print(f"  -> {method1} is significantly BETTER than {method2}")
        else:
            print(f"  -> {method2} is significantly BETTER than {method1}")

    return t_stat, p_value, is_significant


def effect_size_cohens_d(values1: List[float], values2: List[float]) -> float:
    """
    计算Cohen's d效应量

    Cohen's d解释:
    - |d| < 0.2: 小效应
    - 0.2 ≤ |d| < 0.5: 中等效应
    - 0.5 ≤ |d| < 0.8: 大效应
    - |d| ≥ 0.8: 非常大效应
    """
    mean1 = np.mean(values1)
    mean2 = np.mean(values2)
    std1 = np.std(values1, ddof=1)
    std2 = np.std(values2, ddof=1)

    # 合并标准差
    n1 = len(values1)
    n2 = len(values2)
    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))

    d = (mean1 - mean2) / pooled_std

    # 解释效应量
    if abs(d) < 0.2:
        interpretation = "小效应"
    elif abs(d) < 0.5:
        interpretation = "中等效应"
    elif abs(d) < 0.8:
        interpretation = "大效应"
    else:
        interpretation = "非常大效应"

    print(f"  Cohen's d: {d:.4f} ({interpretation})")

    return d


def run_all_tests(results: Dict):
    """运行所有统计检验"""

    print("="*70)
    print("Statistical Significance Tests")
    print("="*70)

    methods = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']

    # 存储所有检验结果
    test_results = {}

    # SimpleFusion vs 其他方法
    for metric in metrics:
        print(f"\n{'='*70}")
        print(f"Metric: {metric.upper()}")
        print(f"{'='*70}")

        simple_values = results['SimpleFusion'][metric]['values']

        for method in methods:
            if method == 'SimpleFusion':
                continue

            other_values = results[method][metric]['values']

            # 配对t检验
            t_stat, p_value, is_sig = paired_t_test(
                simple_values, other_values,
                'SimpleFusion', method, metric
            )

            # 效应量
            d = effect_size_cohens_d(simple_values, other_values)

            # 保存结果
            key = f"SimpleFusion_vs_{method}_{metric}"
            test_results[key] = {
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'is_significant': bool(is_sig),
                'cohens_d': float(d),
                'SimpleFusion_mean': float(np.mean(simple_values)),
                'other_mean': float(np.mean(other_values))
            }

    # MMFormer vs MBT
    print(f"\n{'='*70}")
    print("Additional Comparison: MMFormer vs MBT")
    print(f"{'='*70}")

    for metric in metrics:
        print(f"\n--- {metric.upper()} ---")

        mmformer_values = results['MMFormer'][metric]['values']
        mbt_values = results['MBT'][metric]['values']

        t_stat, p_value, is_sig = paired_t_test(
            mmformer_values, mbt_values,
            'MMFormer', 'MBT', metric
        )

        d = effect_size_cohens_d(mmformer_values, mbt_values)

        key = f"MMFormer_vs_MBT_{metric}"
        test_results[key] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'is_significant': bool(is_sig),
            'cohens_d': float(d),
            'MMFormer_mean': float(np.mean(mmformer_values)),
            'MBT_mean': float(np.mean(mbt_values))
        }

    return test_results


def generate_summary_table(test_results: Dict) -> str:
    """生成统计检验总结表格"""

    md_table = "# Statistical Significance Test Results\n\n"
    md_table += "## SimpleFusion vs Other Methods\n\n"
    md_table += "| Comparison | Metric | p-value | Significant | Cohen's d | Effect Size |\n"
    md_table += "|------------|--------|---------|-------------|-----------|-------------|\n"

    for key, result in test_results.items():
        if 'SimpleFusion_vs' in key:
            parts = key.split('_')
            method = parts[2]
            metric = parts[3]

            sig_mark = "YES" if result['is_significant'] else "NO"

            # 效应量解释
            d = abs(result['cohens_d'])
            if d < 0.2:
                effect = "小"
            elif d < 0.5:
                effect = "中"
            elif d < 0.8:
                effect = "大"
            else:
                effect = "非常大"

            md_table += f"| SimpleFusion vs {method} | {metric} | "
            md_table += f"{result['p_value']:.4f} | {sig_mark} | "
            md_table += f"{result['cohens_d']:.3f} | {effect} |\n"

    md_table += "\n## MMFormer vs MBT\n\n"
    md_table += "| Metric | p-value | Significant | Cohen's d | Effect Size |\n"
    md_table += "|--------|---------|-------------|-----------|-------------|\n"

    for key, result in test_results.items():
        if 'MMFormer_vs_MBT' in key:
            metric = key.split('_')[-1]

            sig_mark = "YES" if result['is_significant'] else "NO"

            d = abs(result['cohens_d'])
            if d < 0.2:
                effect = "小"
            elif d < 0.5:
                effect = "中"
            elif d < 0.8:
                effect = "大"
            else:
                effect = "非常大"

            md_table += f"| {metric} | {result['p_value']:.4f} | {sig_mark} | "
            md_table += f"{result['cohens_d']:.3f} | {effect} |\n"

    md_table += "\n## 解释\n\n"
    md_table += "- **p-value < 0.05**: 差异显著（拒绝零假设）\n"
    md_table += "- **Cohen's d**: 效应量，衡量差异的实际大小\n"
    md_table += "  - |d| < 0.2: 小效应\n"
    md_table += "  - 0.2 ≤ |d| < 0.5: 中等效应\n"
    md_table += "  - 0.5 ≤ |d| < 0.8: 大效应\n"
    md_table += "  - |d| ≥ 0.8: 非常大效应\n"

    return md_table


def main():
    """主函数"""
    # 加载结果
    results_dir = "./results/baselines/quick_experiment"
    results_file = os.path.join(results_dir, "performance_metrics.json")

    print(f"Loading results from: {results_file}")
    results = load_results(results_file)

    # 运行统计检验
    test_results = run_all_tests(results)

    # 保存结果
    output_file = os.path.join(results_dir, "statistical_tests.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"Statistical test results saved to: {output_file}")
    print(f"{'='*70}")

    # 生成总结表格
    summary_table = generate_summary_table(test_results)

    summary_file = os.path.join(results_dir, "statistical_tests_summary.md")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(summary_table)

    print(f"Summary table saved to: {summary_file}")

    # 打印关键结论
    print(f"\n{'='*70}")
    print("KEY FINDINGS")
    print(f"{'='*70}")

    # 统计SimpleFusion显著优于其他方法的指标数量
    simple_vs_mmformer = sum(
        1 for k, v in test_results.items()
        if 'SimpleFusion_vs_MMFormer' in k and v['is_significant'] and v['SimpleFusion_mean'] > v['other_mean']
    )

    simple_vs_mbt = sum(
        1 for k, v in test_results.items()
        if 'SimpleFusion_vs_MBT' in k and v['is_significant'] and v['SimpleFusion_mean'] > v['other_mean']
    )

    print(f"\nSimpleFusion significantly outperforms:")
    print(f"  - MMFormer: {simple_vs_mmformer}/5 metrics")
    print(f"  - MBT: {simple_vs_mbt}/5 metrics")

    print("\nStatistical tests completed successfully!")


if __name__ == "__main__":
    main()
