#!/usr/bin/env python3
"""
训练监控器
监控训练进度、指标和系统资源
"""

import json
import psutil
import time
from pathlib import Path
from datetime import datetime
import torch


class TrainingMonitor:
    """训练监控器"""

    def __init__(self, project='runs/train', name='exp'):
        """
        初始化监控器

        Args:
            project: 项目目录
            name: 实验名称
        """
        self.project = project
        self.name = name
        self.log_dir = Path(project) / name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.start_time = time.time()
        self.metrics_history = []
        self.system_stats = []

    def log_epoch(self, epoch, metrics):
        """
        记录每轮指标

        Args:
            epoch: 当前轮数
            metrics: 指标字典
        """
        timestamp = datetime.now().isoformat()
        elapsed = time.time() - self.start_time

        log_entry = {
            'timestamp': timestamp,
            'epoch': epoch,
            'elapsed_seconds': elapsed,
            'metrics': metrics
        }

        self.metrics_history.append(log_entry)

        # 实时保存
        self._save_metrics()

    def log_system_stats(self):
        """记录系统资源使用"""
        stats = {
            'timestamp': datetime.now().isoformat(),
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_used_gb': psutil.virtual_memory().used / (1024**3),
            'memory_total_gb': psutil.virtual_memory().total / (1024**3),
        }

        # GPU统计
        if torch.cuda.is_available():
            stats['gpu_memory_allocated_gb'] = torch.cuda.memory_allocated() / (1024**3)
            stats['gpu_memory_reserved_gb'] = torch.cuda.memory_reserved() / (1024**3)
            stats['gpu_memory_total_gb'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)

            # GPU利用率（使用pynvml库）
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                stats['gpu_utilization'] = util.gpu
                pynvml.nvmlShutdown()
            except Exception:
                # 如果pynvml不可用，设置为None
                stats['gpu_utilization'] = None

        self.system_stats.append(stats)
        return stats

    def print_progress(self, epoch, total_epochs, metrics, cost_tracker=None):
        """
        打印训练进度

        Args:
            epoch: 当前轮数
            total_epochs: 总轮数
            metrics: 当前指标
            cost_tracker: 成本追踪器（可选）
        """
        progress = (epoch / total_epochs) * 100
        elapsed = time.time() - self.start_time
        elapsed_hours = elapsed / 3600

        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{total_epochs} ({progress:.1f}%)")
        print(f"{'='*60}")

        # 训练指标
        if 'train' in metrics:
            print(f"训练损失: {metrics['train'].get('loss', 'N/A')}")

        # 验证指标
        if 'val' in metrics:
            val_metrics = metrics['val']
            print(f"验证指标:")
            print(f"  mAP@0.5: {val_metrics.get('map50', 'N/A')}")
            print(f"  mAP@0.5:0.95: {val_metrics.get('map', 'N/A')}")
            print(f"  Precision: {val_metrics.get('precision', 'N/A')}")
            print(f"  Recall: {val_metrics.get('recall', 'N/A')}")

        # 时间统计
        print(f"\n时间统计:")
        print(f"  已用时间: {elapsed_hours:.2f} 小时")
        if epoch > 0:
            avg_time_per_epoch = elapsed / epoch
            remaining_epochs = total_epochs - epoch
            eta_seconds = avg_time_per_epoch * remaining_epochs
            eta_hours = eta_seconds / 3600
            print(f"  预计剩余: {eta_hours:.2f} 小时")

        # 成本统计
        if cost_tracker:
            current_cost = cost_tracker.get_current_cost()
            remaining_budget = cost_tracker.get_remaining_budget()
            print(f"\n成本统计:")
            print(f"  当前成本: ¥{current_cost:.2f}")
            print(f"  剩余预算: ¥{remaining_budget:.2f}")

            # 估算总成本
            estimate = cost_tracker.estimate_total_cost(epoch, total_epochs)
            if estimate:
                print(f"  估算总成本: ¥{estimate['estimated_total_cost']:.2f}")
                if estimate['will_exceed_budget']:
                    print(f"  ⚠️  警告: 预计超出预算!")

        # 系统资源
        sys_stats = self.log_system_stats()
        print(f"\n系统资源:")
        print(f"  CPU: {sys_stats['cpu_percent']:.1f}%")
        print(f"  内存: {sys_stats['memory_percent']:.1f}% ({sys_stats['memory_used_gb']:.1f}/{sys_stats['memory_total_gb']:.1f} GB)")
        if 'gpu_memory_allocated_gb' in sys_stats:
            print(f"  GPU显存: {sys_stats['gpu_memory_allocated_gb']:.1f}/{sys_stats['gpu_memory_total_gb']:.1f} GB")

        print(f"{'='*60}\n")

    def _save_metrics(self):
        """保存指标历史"""
        metrics_file = self.log_dir / 'metrics_history.json'
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(self.metrics_history, f, indent=2, ensure_ascii=False)

    def save_system_stats(self):
        """保存系统统计"""
        stats_file = self.log_dir / 'system_stats.json'
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.system_stats, f, indent=2, ensure_ascii=False)

    def save_summary(self, summary_data):
        """
        保存训练摘要

        Args:
            summary_data: 摘要数据字典
        """
        summary_file = self.log_dir / 'training_summary.json'

        # 添加时间信息
        summary_data['start_time'] = datetime.fromtimestamp(self.start_time).isoformat()
        summary_data['end_time'] = datetime.now().isoformat()
        summary_data['duration_hours'] = (time.time() - self.start_time) / 3600

        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)

        try:
            print(f"✅ 训练摘要已保存: {summary_file}")
        except UnicodeEncodeError:
            print(f"Training summary saved: {summary_file}")

    def get_best_metrics(self):
        """获取最佳指标"""
        if not self.metrics_history:
            return None

        best_map50 = max(self.metrics_history,
                        key=lambda x: x['metrics'].get('val', {}).get('map50', 0))

        return {
            'best_epoch': best_map50['epoch'],
            'best_map50': best_map50['metrics']['val']['map50'],
            'best_map': best_map50['metrics']['val'].get('map', 0),
            'best_precision': best_map50['metrics']['val'].get('precision', 0),
            'best_recall': best_map50['metrics']['val'].get('recall', 0)
        }


if __name__ == '__main__':
    # 测试
    monitor = TrainingMonitor(project='test_runs', name='test_exp')

    # 模拟训练
    for epoch in range(1, 6):
        metrics = {
            'train': {'loss': 0.5 - epoch * 0.05},
            'val': {
                'map50': 0.6 + epoch * 0.05,
                'map': 0.4 + epoch * 0.04,
                'precision': 0.7 + epoch * 0.03,
                'recall': 0.65 + epoch * 0.03
            }
        }

        monitor.log_epoch(epoch, metrics)
        monitor.print_progress(epoch, 5, metrics)
        time.sleep(1)

    # 保存摘要
    monitor.save_summary({
        'model': 'yolov8n',
        'dataset': 'forklift',
        'final_metrics': monitor.get_best_metrics()
    })

    monitor.save_system_stats()
