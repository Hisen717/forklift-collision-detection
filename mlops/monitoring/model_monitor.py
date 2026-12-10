"""
模型性能监控 - 实时跟踪模型推理性能和准确率
"""
import time
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import numpy as np
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import mlflow
from collections import deque


@dataclass
class PredictionMetrics:
    """预测指标"""
    timestamp: str
    inference_time: float
    confidence: float
    num_detections: int
    image_size: tuple
    model_version: str


class ModelMonitor:
    """模型性能监控器"""

    def __init__(self, model_name: str = "forklift_detector", window_size: int = 1000):
        self.model_name = model_name
        self.window_size = window_size

        # 指标历史（滑动窗口）
        self.inference_times = deque(maxlen=window_size)
        self.confidences = deque(maxlen=window_size)
        self.detection_counts = deque(maxlen=window_size)

        # Prometheus指标
        self.setup_prometheus_metrics()

        # MLflow
        self.mlflow_client = mlflow.tracking.MlflowClient()

    def setup_prometheus_metrics(self):
        """设置Prometheus指标"""
        # 推理计数器
        self.inference_counter = Counter(
            'model_inference_total',
            'Total number of model inferences',
            ['model_name', 'model_version']
        )

        # 推理时间直方图
        self.inference_time_histogram = Histogram(
            'model_inference_duration_seconds',
            'Model inference duration in seconds',
            ['model_name', 'model_version'],
            buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0]
        )

        # 检测数量直方图
        self.detection_count_histogram = Histogram(
            'model_detections_count',
            'Number of detections per inference',
            ['model_name', 'model_version'],
            buckets=[0, 1, 2, 3, 5, 10, 20, 50, 100]
        )

        # 平均置信度
        self.avg_confidence_gauge = Gauge(
            'model_avg_confidence',
            'Average confidence score',
            ['model_name', 'model_version']
        )

        # 数据漂移指标
        self.data_drift_gauge = Gauge(
            'model_data_drift_score',
            'Data drift detection score',
            ['model_name', 'model_version']
        )

    def log_prediction(self, metrics: PredictionMetrics):
        """记录单次预测指标"""
        # 更新滑动窗口
        self.inference_times.append(metrics.inference_time)
        self.confidences.append(metrics.confidence)
        self.detection_counts.append(metrics.num_detections)

        # 更新Prometheus指标
        self.inference_counter.labels(
            model_name=self.model_name,
            model_version=metrics.model_version
        ).inc()

        self.inference_time_histogram.labels(
            model_name=self.model_name,
            model_version=metrics.model_version
        ).observe(metrics.inference_time)

        self.detection_count_histogram.labels(
            model_name=self.model_name,
            model_version=metrics.model_version
        ).observe(metrics.num_detections)

        # 更新平均置信度
        if len(self.confidences) > 0:
            avg_conf = np.mean(list(self.confidences))
            self.avg_confidence_gauge.labels(
                model_name=self.model_name,
                model_version=metrics.model_version
            ).set(avg_conf)

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if len(self.inference_times) == 0:
            return {}

        return {
            'inference_time': {
                'mean': np.mean(list(self.inference_times)),
                'median': np.median(list(self.inference_times)),
                'p95': np.percentile(list(self.inference_times), 95),
                'p99': np.percentile(list(self.inference_times), 99),
                'max': np.max(list(self.inference_times))
            },
            'confidence': {
                'mean': np.mean(list(self.confidences)),
                'median': np.median(list(self.confidences)),
                'std': np.std(list(self.confidences))
            },
            'detections': {
                'mean': np.mean(list(self.detection_counts)),
                'median': np.median(list(self.detection_counts)),
                'max': np.max(list(self.detection_counts))
            },
            'total_predictions': len(self.inference_times)
        }

    def detect_data_drift(self, reference_stats: Dict, threshold: float = 0.1) -> bool:
        """检测数据漂移

        比较当前统计数据与参考统计数据，检测是否发生漂移
        """
        current_stats = self.get_statistics()

        if not current_stats or not reference_stats:
            return False

        # 计算置信度分布的KL散度
        current_conf = np.array(list(self.confidences))
        reference_conf = reference_stats.get('confidence_distribution', [])

        if len(reference_conf) == 0:
            return False

        # 简化的漂移检测：比较均值和标准差
        current_mean = current_stats['confidence']['mean']
        current_std = current_stats['confidence']['std']
        reference_mean = np.mean(reference_conf)
        reference_std = np.std(reference_conf)

        # 计算标准化差异
        mean_diff = abs(current_mean - reference_mean) / (reference_std + 1e-10)
        std_diff = abs(current_std - reference_std) / (reference_std + 1e-10)

        drift_score = (mean_diff + std_diff) / 2

        # 更新Prometheus指标
        self.data_drift_gauge.labels(
            model_name=self.model_name,
            model_version='current'
        ).set(drift_score)

        return drift_score > threshold

    def check_performance_degradation(self, baseline_metrics: Dict,
                                     threshold: float = 0.1) -> bool:
        """检查性能退化"""
        current_stats = self.get_statistics()

        if not current_stats or not baseline_metrics:
            return False

        # 比较推理时间
        current_p95 = current_stats['inference_time']['p95']
        baseline_p95 = baseline_metrics.get('inference_time_p95', current_p95)

        time_degradation = (current_p95 - baseline_p95) / baseline_p95

        # 比较平均置信度
        current_conf = current_stats['confidence']['mean']
        baseline_conf = baseline_metrics.get('avg_confidence', current_conf)

        conf_degradation = (baseline_conf - current_conf) / baseline_conf

        return time_degradation > threshold or conf_degradation > threshold

    def log_to_mlflow(self, run_id: Optional[str] = None):
        """将监控指标记录到MLflow"""
        stats = self.get_statistics()

        if not stats:
            return

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({
                'monitoring/inference_time_mean': stats['inference_time']['mean'],
                'monitoring/inference_time_p95': stats['inference_time']['p95'],
                'monitoring/inference_time_p99': stats['inference_time']['p99'],
                'monitoring/avg_confidence': stats['confidence']['mean'],
                'monitoring/avg_detections': stats['detections']['mean'],
                'monitoring/total_predictions': stats['total_predictions']
            })


def start_monitoring_server(port: int = 8000):
    """启动监控服务器"""
    start_http_server(port)
    print(f"监控服务器已启动，端口: {port}")
    print(f"访问 http://localhost:{port}/metrics 查看指标")


if __name__ == "__main__":
    # 示例用法
    monitor = ModelMonitor()
    start_monitoring_server(8000)

    # 模拟预测
    for i in range(100):
        metrics = PredictionMetrics(
            timestamp=datetime.now().isoformat(),
            inference_time=np.random.uniform(0.02, 0.1),
            confidence=np.random.uniform(0.7, 0.95),
            num_detections=np.random.randint(1, 10),
            image_size=(640, 640),
            model_version="v1.0"
        )
        monitor.log_prediction(metrics)
        time.sleep(0.1)

    print(monitor.get_statistics())
