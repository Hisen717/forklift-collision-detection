"""
消融实验模块
验证各模块的贡献：单模态vs多模态、时序推理、对比学习、双摄像头融合
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path
import json

from .metrics import MetricsCalculator, PerformanceMetrics


logger = logging.getLogger(__name__)


@dataclass
class AblationConfig:
    """消融实验配置"""
    name: str
    description: str

    # 模块开关
    use_multimodal: bool = True  # 多模态融合
    use_temporal: bool = True  # 时序推理
    use_contrastive: bool = True  # 对比学习
    use_dual_camera: bool = True  # 双摄像头
    use_attention: bool = True  # 注意力机制

    # 模态选择
    use_video: bool = True
    use_sensor: bool = True
    use_environment: bool = True


@dataclass
class AblationResult:
    """消融实验结果"""
    config: AblationConfig
    metrics: PerformanceMetrics

    # 相对基线的变化
    accuracy_delta: float = 0.0
    f1_delta: float = 0.0
    inference_time_delta: float = 0.0

    # 模块贡献度
    contribution_score: float = 0.0


class AblationStudy:
    """消融实验研究"""

    def __init__(
        self,
        model_class,
        data_loader,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        num_classes: int = 24,
        class_names: List[str] = None
    ):
        """
        初始化消融实验

        Args:
            model_class: 模型类
            data_loader: 数据加载器
            device: 设备
            num_classes: 类别数
            class_names: 类别名称
        """
        self.model_class = model_class
        self.data_loader = data_loader
        self.device = device
        self.num_classes = num_classes
        self.class_names = class_names

        self.results: List[AblationResult] = []
        self.baseline_metrics: Optional[PerformanceMetrics] = None

    def define_experiments(self) -> List[AblationConfig]:
        """定义消融实验配置"""
        experiments = []

        # 1. 完整模型（基线）
        experiments.append(AblationConfig(
            name="baseline",
            description="完整模型（所有模块启用）",
            use_multimodal=True,
            use_temporal=True,
            use_contrastive=True,
            use_dual_camera=True,
            use_attention=True,
            use_video=True,
            use_sensor=True,
            use_environment=True
        ))

        # 2. 单模态实验
        experiments.append(AblationConfig(
            name="video_only",
            description="仅视频模态",
            use_multimodal=False,
            use_temporal=True,
            use_contrastive=True,
            use_dual_camera=True,
            use_attention=True,
            use_video=True,
            use_sensor=False,
            use_environment=False
        ))

        experiments.append(AblationConfig(
            name="sensor_only",
            description="仅传感器模态",
            use_multimodal=False,
            use_temporal=True,
            use_contrastive=False,
            use_dual_camera=False,
            use_attention=True,
            use_video=False,
            use_sensor=True,
            use_environment=False
        ))

        # 3. 无时序推理
        experiments.append(AblationConfig(
            name="no_temporal",
            description="无时序推理模块",
            use_multimodal=True,
            use_temporal=False,
            use_contrastive=True,
            use_dual_camera=True,
            use_attention=True,
            use_video=True,
            use_sensor=True,
            use_environment=True
        ))

        # 4. 无对比学习
        experiments.append(AblationConfig(
            name="no_contrastive",
            description="无对比学习",
            use_multimodal=True,
            use_temporal=True,
            use_contrastive=False,
            use_dual_camera=True,
            use_attention=True,
            use_video=True,
            use_sensor=True,
            use_environment=True
        ))

        # 5. 单摄像头
        experiments.append(AblationConfig(
            name="single_camera",
            description="单摄像头（无双摄融合）",
            use_multimodal=True,
            use_temporal=True,
            use_contrastive=True,
            use_dual_camera=False,
            use_attention=True,
            use_video=True,
            use_sensor=True,
            use_environment=True
        ))

        # 6. 无注意力机制
        experiments.append(AblationConfig(
            name="no_attention",
            description="无注意力机制",
            use_multimodal=True,
            use_temporal=True,
            use_contrastive=True,
            use_dual_camera=True,
            use_attention=False,
            use_video=True,
            use_sensor=True,
            use_environment=True
        ))

        # 7. 视频+传感器（无环境）
        experiments.append(AblationConfig(
            name="no_environment",
            description="无环境数据",
            use_multimodal=True,
            use_temporal=True,
            use_contrastive=True,
            use_dual_camera=True,
            use_attention=True,
            use_video=True,
            use_sensor=True,
            use_environment=False
        ))

        # 8. 最小配置
        experiments.append(AblationConfig(
            name="minimal",
            description="最小配置（仅视频+单摄像头）",
            use_multimodal=False,
            use_temporal=False,
            use_contrastive=False,
            use_dual_camera=False,
            use_attention=False,
            use_video=True,
            use_sensor=False,
            use_environment=False
        ))

        return experiments

    def run_experiment(
        self,
        config: AblationConfig,
        model_path: Optional[str] = None
    ) -> AblationResult:
        """
        运行单个消融实验

        Args:
            config: 实验配置
            model_path: 模型权重路径

        Returns:
            实验结果
        """
        logger.info(f"运行消融实验: {config.name} - {config.description}")

        # 创建模型
        model = self._create_model(config)

        # 加载权重
        if model_path and Path(model_path).exists():
            model.load_state_dict(torch.load(model_path, map_location=self.device))

        model = model.to(self.device)
        model.eval()

        # 创建指标计算器
        calculator = MetricsCalculator(
            num_classes=self.num_classes,
            class_names=self.class_names
        )

        # 评估
        import time
        import psutil

        process = psutil.Process()

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.data_loader):
                # 准备数据
                inputs, labels = self._prepare_batch(batch, config)
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                # 推理
                start_time = time.time()
                mem_before = process.memory_info().rss / 1024 / 1024  # MB

                outputs = model(inputs)

                inference_time = time.time() - start_time
                mem_after = process.memory_info().rss / 1024 / 1024
                memory_usage = mem_after - mem_before

                # 获取预测
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = outputs.argmax(dim=1).cpu().numpy()
                labels_np = labels.cpu().numpy()

                # 记录每个样本
                for i in range(len(labels_np)):
                    calculator.add_inference_record(
                        sample_id=f"batch_{batch_idx}_sample_{i}",
                        true_label=labels_np[i],
                        pred_label=preds[i],
                        pred_probs=probs[i],
                        inference_time=inference_time / len(labels_np),
                        memory_usage=memory_usage
                    )

        # 计算指标
        metrics = calculator.calculate_metrics()

        # 计算相对基线的变化
        accuracy_delta = 0.0
        f1_delta = 0.0
        inference_time_delta = 0.0
        contribution_score = 0.0

        if self.baseline_metrics is not None:
            accuracy_delta = metrics.accuracy - self.baseline_metrics.accuracy
            f1_delta = metrics.f1_score - self.baseline_metrics.f1_score
            inference_time_delta = metrics.avg_inference_time - self.baseline_metrics.avg_inference_time

            # 计算贡献度（准确率提升 - 时间增加的惩罚）
            contribution_score = accuracy_delta - (inference_time_delta / 10.0)

        result = AblationResult(
            config=config,
            metrics=metrics,
            accuracy_delta=accuracy_delta,
            f1_delta=f1_delta,
            inference_time_delta=inference_time_delta,
            contribution_score=contribution_score
        )

        return result

    def run_all_experiments(
        self,
        model_paths: Optional[Dict[str, str]] = None
    ) -> List[AblationResult]:
        """
        运行所有消融实验

        Args:
            model_paths: 各配置的模型路径字典

        Returns:
            所有实验结果
        """
        experiments = self.define_experiments()
        self.results = []

        for config in experiments:
            model_path = None
            if model_paths and config.name in model_paths:
                model_path = model_paths[config.name]

            result = self.run_experiment(config, model_path)
            self.results.append(result)

            # 保存基线指标
            if config.name == "baseline":
                self.baseline_metrics = result.metrics

            logger.info(f"完成实验 {config.name}: "
                       f"Acc={result.metrics.accuracy:.4f}, "
                       f"F1={result.metrics.f1_score:.4f}, "
                       f"Time={result.metrics.avg_inference_time:.4f}s")

        return self.results

    def _create_model(self, config: AblationConfig):
        """根据配置创建模型"""
        # 这里需要根据实际模型类来实现
        # 示例：传递配置参数到模型
        model = self.model_class(
            use_multimodal=config.use_multimodal,
            use_temporal=config.use_temporal,
            use_contrastive=config.use_contrastive,
            use_dual_camera=config.use_dual_camera,
            use_attention=config.use_attention,
            num_classes=self.num_classes
        )
        return model

    def _prepare_batch(self, batch, config: AblationConfig):
        """根据配置准备批次数据"""
        # 这里需要根据实际数据格式来实现
        # 示例：根据配置选择性使用数据
        inputs = batch['video'] if config.use_video else None

        if config.use_multimodal:
            if config.use_sensor and 'sensor' in batch:
                # 融合传感器数据
                pass
            if config.use_environment and 'environment' in batch:
                # 融合环境数据
                pass

        labels = batch['label']
        return inputs, labels

    def generate_report(self, output_path: str):
        """生成消融实验报告"""
        if not self.results:
            raise ValueError("没有实验结果")

        report = []
        report.append("=" * 80)
        report.append("消融实验报告")
        report.append("=" * 80)
        report.append("")

        # 按准确率排序
        sorted_results = sorted(
            self.results,
            key=lambda x: x.metrics.accuracy,
            reverse=True
        )

        report.append("实验结果汇总（按准确率排序）:")
        report.append("-" * 80)
        report.append(f"{'实验名称':<20} {'准确率':<10} {'F1分数':<10} {'推理时间':<12} {'贡献度':<10}")
        report.append("-" * 80)

        for result in sorted_results:
            report.append(
                f"{result.config.name:<20} "
                f"{result.metrics.accuracy:<10.4f} "
                f"{result.metrics.f1_score:<10.4f} "
                f"{result.metrics.avg_inference_time:<12.4f} "
                f"{result.contribution_score:<10.4f}"
            )

        report.append("")
        report.append("=" * 80)
        report.append("详细分析:")
        report.append("=" * 80)

        for result in self.results:
            report.append("")
            report.append(f"实验: {result.config.name}")
            report.append(f"描述: {result.config.description}")
            report.append(f"准确率: {result.metrics.accuracy:.4f} (Δ {result.accuracy_delta:+.4f})")
            report.append(f"F1分数: {result.metrics.f1_score:.4f} (Δ {result.f1_delta:+.4f})")
            report.append(f"推理时间: {result.metrics.avg_inference_time:.4f}s (Δ {result.inference_time_delta:+.4f}s)")
            report.append(f"贡献度: {result.contribution_score:.4f}")
            report.append("-" * 80)

        # 关键发现
        report.append("")
        report.append("=" * 80)
        report.append("关键发现:")
        report.append("=" * 80)

        # 找出最佳配置
        best_result = max(self.results, key=lambda x: x.metrics.accuracy)
        report.append(f"1. 最佳准确率配置: {best_result.config.name} ({best_result.metrics.accuracy:.4f})")

        # 找出最快配置
        fastest_result = min(self.results, key=lambda x: x.metrics.avg_inference_time)
        report.append(f"2. 最快推理配置: {fastest_result.config.name} ({fastest_result.metrics.avg_inference_time:.4f}s)")

        # 找出最佳平衡
        best_balance = max(self.results, key=lambda x: x.contribution_score)
        report.append(f"3. 最佳平衡配置: {best_balance.config.name} (贡献度: {best_balance.contribution_score:.4f})")

        # 模块贡献分析
        if self.baseline_metrics:
            report.append("")
            report.append("模块贡献分析:")

            # 多模态贡献
            video_only = next((r for r in self.results if r.config.name == "video_only"), None)
            if video_only:
                multimodal_gain = self.baseline_metrics.accuracy - video_only.metrics.accuracy
                report.append(f"  - 多模态融合贡献: +{multimodal_gain:.4f}")

            # 时序推理贡献
            no_temporal = next((r for r in self.results if r.config.name == "no_temporal"), None)
            if no_temporal:
                temporal_gain = self.baseline_metrics.accuracy - no_temporal.metrics.accuracy
                report.append(f"  - 时序推理贡献: +{temporal_gain:.4f}")

            # 对比学习贡献
            no_contrastive = next((r for r in self.results if r.config.name == "no_contrastive"), None)
            if no_contrastive:
                contrastive_gain = self.baseline_metrics.accuracy - no_contrastive.metrics.accuracy
                report.append(f"  - 对比学习贡献: +{contrastive_gain:.4f}")

            # 双摄像头贡献
            single_camera = next((r for r in self.results if r.config.name == "single_camera"), None)
            if single_camera:
                dual_camera_gain = self.baseline_metrics.accuracy - single_camera.metrics.accuracy
                report.append(f"  - 双摄像头融合贡献: +{dual_camera_gain:.4f}")

        report.append("")
        report.append("=" * 80)

        # 保存报告
        report_text = "\n".join(report)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        logger.info(f"消融实验报告已保存到: {output_path}")

        return report_text

    def save_results(self, output_path: str):
        """保存实验结果为JSON"""
        results_dict = []

        for result in self.results:
            results_dict.append({
                'config': {
                    'name': result.config.name,
                    'description': result.config.description,
                    'use_multimodal': result.config.use_multimodal,
                    'use_temporal': result.config.use_temporal,
                    'use_contrastive': result.config.use_contrastive,
                    'use_dual_camera': result.config.use_dual_camera,
                    'use_attention': result.config.use_attention,
                },
                'metrics': {
                    'accuracy': result.metrics.accuracy,
                    'precision': result.metrics.precision,
                    'recall': result.metrics.recall,
                    'f1_score': result.metrics.f1_score,
                    'macro_f1': result.metrics.macro_f1,
                    'weighted_f1': result.metrics.weighted_f1,
                    'avg_inference_time': result.metrics.avg_inference_time,
                    'avg_memory_usage': result.metrics.avg_memory_usage,
                },
                'deltas': {
                    'accuracy_delta': result.accuracy_delta,
                    'f1_delta': result.f1_delta,
                    'inference_time_delta': result.inference_time_delta,
                    'contribution_score': result.contribution_score,
                }
            })

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"实验结果已保存到: {output_path}")
