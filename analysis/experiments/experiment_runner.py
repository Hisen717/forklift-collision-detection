"""
实验运行器
协调整个实验评估流程
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging
import json
from datetime import datetime

from .metrics import MetricsCalculator, PerformanceMetrics
from .ablation_study import AblationStudy
from .benchmark import PerformanceBenchmark
from .visualizer import ExperimentVisualizer

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """实验运行器"""

    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        num_classes: int = 24,
        class_names: List[str] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        output_dir: str = './experiment_results'
    ):
        """
        初始化实验运行器

        Args:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            num_classes: 类别数
            class_names: 类别名称
            device: 设备
            output_dir: 输出目录
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 创建时间戳目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / timestamp
        self.run_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"实验结果将保存到: {self.run_dir}")

    def run_full_evaluation(
        self,
        run_ablation: bool = True,
        run_benchmark: bool = True,
        generate_visualizations: bool = True
    ) -> Dict:
        """
        运行完整评估

        Args:
            run_ablation: 是否运行消融实验
            run_benchmark: 是否运行性能基准测试
            generate_visualizations: 是否生成可视化

        Returns:
            评估结果字典
        """
        logger.info("=" * 80)
        logger.info("开始完整系统评估")
        logger.info("=" * 80)

        results = {}

        # 1. 基础评估
        logger.info("\n1. 运行基础评估...")
        base_metrics = self._run_base_evaluation()
        results['base_evaluation'] = base_metrics

        # 保存基础评估结果
        self._save_base_metrics(base_metrics)

        # 2. 消融实验
        if run_ablation:
            logger.info("\n2. 运行消融实验...")
            ablation_results = self._run_ablation_study()
            results['ablation_study'] = ablation_results

        # 3. 性能基准测试
        if run_benchmark:
            logger.info("\n3. 运行性能基准测试...")
            benchmark_results = self._run_benchmark()
            results['benchmark'] = benchmark_results

        # 4. 生成可视化
        if generate_visualizations:
            logger.info("\n4. 生成可视化...")
            self._generate_visualizations(results)

        # 5. 生成综合报告
        logger.info("\n5. 生成综合报告...")
        self._generate_comprehensive_report(results)

        logger.info("\n" + "=" * 80)
        logger.info("评估完成！")
        logger.info(f"结果保存在: {self.run_dir}")
        logger.info("=" * 80)

        return results

    def _run_base_evaluation(self) -> PerformanceMetrics:
        """运行基础评估"""
        calculator = MetricsCalculator(
            num_classes=self.num_classes,
            class_names=self.class_names
        )

        self.model.eval()
        self.model.to(self.device)

        import time
        import psutil

        process = psutil.Process()

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                inputs = batch['input'].to(self.device)
                labels = batch['label'].to(self.device)

                # 推理
                start_time = time.time()
                mem_before = process.memory_info().rss / 1024 / 1024

                outputs = self.model(inputs)

                if self.device == 'cuda':
                    torch.cuda.synchronize()

                inference_time = time.time() - start_time
                mem_after = process.memory_info().rss / 1024 / 1024
                memory_usage = mem_after - mem_before

                # 获取预测
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = outputs.argmax(dim=1).cpu().numpy()
                labels_np = labels.cpu().numpy()

                # 记录
                for i in range(len(labels_np)):
                    calculator.add_inference_record(
                        sample_id=f"batch_{batch_idx}_sample_{i}",
                        true_label=labels_np[i],
                        pred_label=preds[i],
                        pred_probs=probs[i],
                        inference_time=inference_time / len(labels_np),
                        memory_usage=memory_usage
                    )

                if (batch_idx + 1) % 10 == 0:
                    logger.info(f"处理进度: {batch_idx + 1}/{len(self.test_loader)}")

        metrics = calculator.calculate_metrics()

        # 打印摘要
        summary = calculator.get_summary(metrics)
        logger.info("\n" + summary)

        return metrics

    def _run_ablation_study(self) -> List:
        """运行消融实验"""
        ablation = AblationStudy(
            model_class=type(self.model),
            data_loader=self.test_loader,
            device=self.device,
            num_classes=self.num_classes,
            class_names=self.class_names
        )

        # 运行所有实验
        results = ablation.run_all_experiments()

        # 生成报告
        report_path = self.run_dir / "ablation_report.txt"
        ablation.generate_report(str(report_path))

        # 保存结果
        results_path = self.run_dir / "ablation_results.json"
        ablation.save_results(str(results_path))

        return results

    def _run_benchmark(self) -> List:
        """运行性能基准测试"""
        benchmark = PerformanceBenchmark(
            model=self.model,
            device=self.device,
            target_latency=15.0,
            min_fps=1.0
        )

        # 运行所有基准测试
        results = benchmark.run_all_benchmarks()

        # 生成报告
        report_path = self.run_dir / "benchmark_report.txt"
        benchmark.generate_report(str(report_path))

        # 保存结果
        results_path = self.run_dir / "benchmark_results.json"
        benchmark.save_results(str(results_path))

        return results

    def _generate_visualizations(self, results: Dict):
        """生成可视化"""
        viz_dir = self.run_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)

        visualizer = ExperimentVisualizer(output_dir=str(viz_dir))

        # 基础评估可视化
        if 'base_evaluation' in results:
            metrics = results['base_evaluation']

            # 混淆矩阵
            if metrics.confusion_matrix is not None:
                visualizer.plot_confusion_matrix(
                    metrics.confusion_matrix,
                    self.class_names,
                    save_path=str(viz_dir / "confusion_matrix.png")
                )

            # ROC曲线
            if metrics.roc_data is not None:
                visualizer.plot_roc_curves(
                    metrics.roc_data,
                    save_path=str(viz_dir / "roc_curves.png")
                )

            # PR曲线
            if metrics.pr_data is not None:
                visualizer.plot_pr_curves(
                    metrics.pr_data,
                    save_path=str(viz_dir / "pr_curves.png")
                )

            # 分类报告热图
            if metrics.classification_report is not None:
                visualizer.plot_classification_report(
                    metrics.classification_report,
                    save_path=str(viz_dir / "classification_report.png")
                )

        # 消融实验可视化
        if 'ablation_study' in results:
            visualizer.plot_ablation_comparison(
                results['ablation_study'],
                save_path=str(viz_dir / "ablation_comparison.png")
            )

        # 基准测试可视化
        if 'benchmark' in results:
            visualizer.plot_benchmark_results(
                results['benchmark'],
                save_path=str(viz_dir / "benchmark_results.png")
            )

        logger.info(f"可视化已保存到: {viz_dir}")

    def _save_base_metrics(self, metrics: PerformanceMetrics):
        """保存基础评估指标"""
        metrics_dict = {
            'accuracy': metrics.accuracy,
            'precision': metrics.precision,
            'recall': metrics.recall,
            'f1_score': metrics.f1_score,
            'macro_precision': metrics.macro_precision,
            'macro_recall': metrics.macro_recall,
            'macro_f1': metrics.macro_f1,
            'weighted_f1': metrics.weighted_f1,
            'avg_inference_time': metrics.avg_inference_time,
            'std_inference_time': metrics.std_inference_time,
            'min_inference_time': metrics.min_inference_time,
            'max_inference_time': metrics.max_inference_time,
            'avg_memory_usage': metrics.avg_memory_usage,
            'peak_memory_usage': metrics.peak_memory_usage,
            'avg_gpu_memory': metrics.avg_gpu_memory,
        }

        # 保存为JSON
        with open(self.run_dir / "base_metrics.json", 'w') as f:
            json.dump(metrics_dict, f, indent=2)

        # 保存混淆矩阵
        if metrics.confusion_matrix is not None:
            import numpy as np
            np.save(self.run_dir / "confusion_matrix.npy", metrics.confusion_matrix)

        # 保存分类报告
        if metrics.classification_report is not None:
            with open(self.run_dir / "classification_report.json", 'w', encoding='utf-8') as f:
                json.dump(metrics.classification_report, f, indent=2, ensure_ascii=False)

    def _generate_comprehensive_report(self, results: Dict):
        """生成综合报告"""
        report = []
        report.append("=" * 80)
        report.append("叉车碰撞检测系统 - 综合评估报告")
        report.append("=" * 80)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        # 1. 基础评估
        if 'base_evaluation' in results:
            metrics = results['base_evaluation']
            report.append("一、基础评估结果")
            report.append("-" * 80)
            report.append(f"准确率: {metrics.accuracy:.4f}")
            report.append(f"精确率: {metrics.precision:.4f}")
            report.append(f"召回率: {metrics.recall:.4f}")
            report.append(f"F1分数: {metrics.f1_score:.4f}")
            report.append(f"宏平均F1: {metrics.macro_f1:.4f}")
            report.append(f"加权F1: {metrics.weighted_f1:.4f}")
            report.append("")
            report.append(f"平均推理时间: {metrics.avg_inference_time:.4f}s")
            report.append(f"推理时间范围: {metrics.min_inference_time:.4f}s - {metrics.max_inference_time:.4f}s")
            report.append(f"平均内存使用: {metrics.avg_memory_usage:.2f} MB")
            report.append(f"峰值内存使用: {metrics.peak_memory_usage:.2f} MB")
            report.append("")

            # 检查是否满足要求
            meets_time_req = 5.0 <= metrics.avg_inference_time <= 15.0
            report.append(f"满足5-15秒推理要求: {'✓ 是' if meets_time_req else '✗ 否'}")
            report.append("")

        # 2. 消融实验总结
        if 'ablation_study' in results:
            report.append("二、消融实验总结")
            report.append("-" * 80)
            ablation_results = results['ablation_study']

            # 找出关键发现
            baseline = next((r for r in ablation_results if r.config.name == "baseline"), None)
            if baseline:
                report.append(f"基线准确率: {baseline.metrics.accuracy:.4f}")

                # 各模块贡献
                video_only = next((r for r in ablation_results if r.config.name == "video_only"), None)
                if video_only:
                    gain = baseline.metrics.accuracy - video_only.metrics.accuracy
                    report.append(f"多模态融合贡献: +{gain:.4f}")

                no_temporal = next((r for r in ablation_results if r.config.name == "no_temporal"), None)
                if no_temporal:
                    gain = baseline.metrics.accuracy - no_temporal.metrics.accuracy
                    report.append(f"时序推理贡献: +{gain:.4f}")

                no_contrastive = next((r for r in ablation_results if r.config.name == "no_contrastive"), None)
                if no_contrastive:
                    gain = baseline.metrics.accuracy - no_contrastive.metrics.accuracy
                    report.append(f"对比学习贡献: +{gain:.4f}")

                single_camera = next((r for r in ablation_results if r.config.name == "single_camera"), None)
                if single_camera:
                    gain = baseline.metrics.accuracy - single_camera.metrics.accuracy
                    report.append(f"双摄像头融合贡献: +{gain:.4f}")

            report.append("")

        # 3. 性能基准测试总结
        if 'benchmark' in results:
            report.append("三、性能基准测试总结")
            report.append("-" * 80)
            benchmark_results = results['benchmark']

            passed = sum(1 for r in benchmark_results if r.meets_requirements)
            total = len(benchmark_results)
            report.append(f"通过测试场景: {passed}/{total} ({passed/total*100:.1f}%)")

            # 最佳/最差场景
            if benchmark_results:
                best = min(benchmark_results, key=lambda x: x.avg_latency)
                worst = max(benchmark_results, key=lambda x: x.avg_latency)
                report.append(f"最低延迟: {best.scenario.name} ({best.avg_latency:.2f}ms)")
                report.append(f"最高延迟: {worst.scenario.name} ({worst.avg_latency:.2f}ms)")

            report.append("")

        # 4. 结论与建议
        report.append("四、结论与建议")
        report.append("-" * 80)

        if 'base_evaluation' in results:
            metrics = results['base_evaluation']

            # 准确率评估
            if metrics.accuracy >= 0.90:
                report.append("✓ 系统准确率优秀（≥90%）")
            elif metrics.accuracy >= 0.80:
                report.append("○ 系统准确率良好（80-90%），建议继续优化")
            else:
                report.append("✗ 系统准确率需要改进（<80%）")

            # 推理时间评估
            if 5.0 <= metrics.avg_inference_time <= 15.0:
                report.append("✓ 推理时间满足要求（5-15秒）")
            elif metrics.avg_inference_time < 5.0:
                report.append("✓ 推理时间优于要求（<5秒）")
            else:
                report.append("✗ 推理时间超出要求（>15秒），需要优化")

            # F1分数评估
            if metrics.f1_score >= 0.85:
                report.append("✓ F1分数优秀（≥85%）")
            elif metrics.f1_score >= 0.75:
                report.append("○ F1分数良好（75-85%）")
            else:
                report.append("✗ F1分数需要改进（<75%）")

        report.append("")
        report.append("建议:")
        report.append("1. 继续收集和标注更多样化的训练数据")
        report.append("2. 针对低准确率类别进行数据增强")
        report.append("3. 优化模型推理速度以满足实时性要求")
        report.append("4. 考虑模型压缩和量化以降低资源占用")
        report.append("5. 在实际环境中进行长期测试验证")

        report.append("")
        report.append("=" * 80)

        # 保存报告
        report_text = "\n".join(report)
        with open(self.run_dir / "comprehensive_report.txt", 'w', encoding='utf-8') as f:
            f.write(report_text)

        logger.info("\n" + report_text)
