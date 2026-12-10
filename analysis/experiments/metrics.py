"""
评估指标计算模块
计算准确率、召回率、F1、推理时间、内存占用等指标
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import time
import psutil
import torch


@dataclass
class PerformanceMetrics:
    """性能指标"""
    # 分类指标
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0

    # 多类别指标
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0

    # 性能指标
    avg_inference_time: float = 0.0  # 秒
    std_inference_time: float = 0.0
    min_inference_time: float = 0.0
    max_inference_time: float = 0.0

    # 资源占用
    avg_memory_usage: float = 0.0  # MB
    peak_memory_usage: float = 0.0
    avg_gpu_memory: float = 0.0  # MB

    # 混淆矩阵
    confusion_matrix: Optional[np.ndarray] = None

    # 分类报告
    classification_report: Optional[Dict] = None

    # ROC/PR曲线数据
    roc_data: Optional[Dict] = None
    pr_data: Optional[Dict] = None


@dataclass
class InferenceRecord:
    """推理记录"""
    sample_id: str
    true_label: int
    pred_label: int
    pred_probs: np.ndarray
    inference_time: float
    memory_usage: float
    timestamp: float


class MetricsCalculator:
    """评估指标计算器"""

    def __init__(self, num_classes: int = 24, class_names: List[str] = None):
        """
        初始化

        Args:
            num_classes: 类别数量
            class_names: 类别名称列表
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.inference_records: List[InferenceRecord] = []

    def add_inference_record(
        self,
        sample_id: str,
        true_label: int,
        pred_label: int,
        pred_probs: np.ndarray,
        inference_time: float,
        memory_usage: float
    ):
        """添加推理记录"""
        record = InferenceRecord(
            sample_id=sample_id,
            true_label=true_label,
            pred_label=pred_label,
            pred_probs=pred_probs,
            inference_time=inference_time,
            memory_usage=memory_usage,
            timestamp=time.time()
        )
        self.inference_records.append(record)

    def calculate_metrics(self) -> PerformanceMetrics:
        """计算所有评估指标"""
        if not self.inference_records:
            raise ValueError("没有推理记录")

        # 提取标签和预测
        y_true = np.array([r.true_label for r in self.inference_records])
        y_pred = np.array([r.pred_label for r in self.inference_records])
        y_probs = np.array([r.pred_probs for r in self.inference_records])

        # 计算分类指标
        accuracy = accuracy_score(y_true, y_pred)

        # 宏平均和加权平均
        macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # 二分类指标（如果适用）
        if self.num_classes == 2:
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
        else:
            precision = macro_precision
            recall = macro_recall
            f1 = macro_f1

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)

        # 分类报告
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )

        # 推理时间统计
        inference_times = [r.inference_time for r in self.inference_records]
        avg_time = np.mean(inference_times)
        std_time = np.std(inference_times)
        min_time = np.min(inference_times)
        max_time = np.max(inference_times)

        # 内存使用统计
        memory_usages = [r.memory_usage for r in self.inference_records]
        avg_memory = np.mean(memory_usages)
        peak_memory = np.max(memory_usages)

        # GPU内存（如果可用）
        avg_gpu_memory = 0.0
        if torch.cuda.is_available():
            avg_gpu_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB

        # ROC曲线数据（多类别使用OvR策略）
        roc_data = self._calculate_roc_curves(y_true, y_probs)

        # PR曲线数据
        pr_data = self._calculate_pr_curves(y_true, y_probs)

        return PerformanceMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            macro_f1=macro_f1,
            weighted_f1=weighted_f1,
            avg_inference_time=avg_time,
            std_inference_time=std_time,
            min_inference_time=min_time,
            max_inference_time=max_time,
            avg_memory_usage=avg_memory,
            peak_memory_usage=peak_memory,
            avg_gpu_memory=avg_gpu_memory,
            confusion_matrix=cm,
            classification_report=report,
            roc_data=roc_data,
            pr_data=pr_data
        )

    def _calculate_roc_curves(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray
    ) -> Dict:
        """计算ROC曲线数据"""
        roc_data = {}

        # 对每个类别计算ROC
        for i in range(self.num_classes):
            # 二值化标签
            y_true_binary = (y_true == i).astype(int)
            y_scores = y_probs[:, i]

            # 计算ROC曲线
            fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores)
            roc_auc = auc(fpr, tpr)

            roc_data[self.class_names[i]] = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': thresholds.tolist(),
                'auc': float(roc_auc)
            }

        # 计算宏平均ROC
        all_fpr = np.unique(np.concatenate([
            roc_data[name]['fpr'] for name in self.class_names
        ]))
        mean_tpr = np.zeros_like(all_fpr)

        for name in self.class_names:
            mean_tpr += np.interp(all_fpr, roc_data[name]['fpr'], roc_data[name]['tpr'])

        mean_tpr /= self.num_classes
        macro_auc = auc(all_fpr, mean_tpr)

        roc_data['macro'] = {
            'fpr': all_fpr.tolist(),
            'tpr': mean_tpr.tolist(),
            'auc': float(macro_auc)
        }

        return roc_data

    def _calculate_pr_curves(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray
    ) -> Dict:
        """计算PR曲线数据"""
        pr_data = {}

        # 对每个类别计算PR曲线
        for i in range(self.num_classes):
            # 二值化标签
            y_true_binary = (y_true == i).astype(int)
            y_scores = y_probs[:, i]

            # 计算PR曲线
            precision, recall, thresholds = precision_recall_curve(y_true_binary, y_scores)
            avg_precision = average_precision_score(y_true_binary, y_scores)

            pr_data[self.class_names[i]] = {
                'precision': precision.tolist(),
                'recall': recall.tolist(),
                'thresholds': thresholds.tolist(),
                'average_precision': float(avg_precision)
            }

        return pr_data

    def reset(self):
        """重置记录"""
        self.inference_records.clear()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def get_summary(self, metrics: PerformanceMetrics) -> str:
        """生成指标摘要"""
        summary = []
        summary.append("=" * 60)
        summary.append("性能评估指标摘要")
        summary.append("=" * 60)

        summary.append("\n分类指标:")
        summary.append(f"  准确率 (Accuracy):        {metrics.accuracy:.4f}")
        summary.append(f"  精确率 (Precision):       {metrics.precision:.4f}")
        summary.append(f"  召回率 (Recall):          {metrics.recall:.4f}")
        summary.append(f"  F1分数 (F1-Score):        {metrics.f1_score:.4f}")
        summary.append(f"  宏平均F1 (Macro F1):      {metrics.macro_f1:.4f}")
        summary.append(f"  加权F1 (Weighted F1):     {metrics.weighted_f1:.4f}")

        summary.append("\n推理性能:")
        summary.append(f"  平均推理时间:             {metrics.avg_inference_time:.4f}s")
        summary.append(f"  标准差:                   {metrics.std_inference_time:.4f}s")
        summary.append(f"  最小/最大时间:            {metrics.min_inference_time:.4f}s / {metrics.max_inference_time:.4f}s")

        # 检查是否满足5-15秒要求
        if 5.0 <= metrics.avg_inference_time <= 15.0:
            summary.append(f"  ✓ 满足5-15秒推理要求")
        else:
            summary.append(f"  ✗ 不满足5-15秒推理要求")

        summary.append("\n资源占用:")
        summary.append(f"  平均内存使用:             {metrics.avg_memory_usage:.2f} MB")
        summary.append(f"  峰值内存使用:             {metrics.peak_memory_usage:.2f} MB")
        if metrics.avg_gpu_memory > 0:
            summary.append(f"  GPU内存使用:              {metrics.avg_gpu_memory:.2f} MB")

        summary.append("\n" + "=" * 60)

        return "\n".join(summary)
