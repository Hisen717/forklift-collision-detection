"""
AI Service Metrics
Prometheus metrics for AI service monitoring
"""

from prometheus_client import Histogram, Counter, Gauge, Info
import time
from functools import wraps
from typing import Callable
import logging

logger = logging.getLogger(__name__)

# AI推理时间直方图
ai_inference_duration = Histogram(
    'ai_inference_duration_seconds',
    'AI inference time in seconds',
    ['operation', 'model_type', 'resolution']
)

# 碰撞检测计数
collision_detected_total = Counter(
    'collision_detected_total',
    'Total number of collisions detected',
    ['severity', 'primary_cause']
)

# 视频处理计数
video_processed_total = Counter(
    'video_processed_total',
    'Total number of videos processed',
    ['status']  # completed/failed
)

# 帧处理计数
frame_processed_total = Counter(
    'frame_processed_total',
    'Total number of frames processed',
    ['camera_id']
)

# 当前活跃跟踪对象数
active_tracks_gauge = Gauge(
    'ai_active_tracks',
    'Number of currently tracked objects'
)

# AI服务状态
ai_service_info = Info(
    'ai_service',
    'AI service information'
)

# 模型加载状态
model_loaded_gauge = Gauge(
    'ai_model_loaded',
    'Whether AI model is loaded (1=loaded, 0=not loaded)',
    ['model_name']
)

# 错误计数
ai_error_total = Counter(
    'ai_error_total',
    'Total number of AI errors',
    ['error_type']
)

# 性能指标
ai_fps_gauge = Gauge(
    'ai_fps',
    'AI processing frames per second',
    ['camera_id']
)


def track_inference_time(operation: str, model_type: str = "yolov8"):
    """
    装饰器：跟踪AI推理时间

    Usage:
        @track_inference_time("video_analysis", "yolov8")
        def analyze_video(...):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 获取分辨率（如果有）
            resolution = kwargs.get('resolution', 'unknown')

            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time

                # 记录成功的推理时间
                ai_inference_duration.labels(
                    operation=operation,
                    model_type=model_type,
                    resolution=resolution
                ).observe(duration)

                return result

            except Exception as e:
                duration = time.time() - start_time

                # 记录失败的推理时间
                ai_inference_duration.labels(
                    operation=f"{operation}_failed",
                    model_type=model_type,
                    resolution=resolution
                ).observe(duration)

                # 记录错误
                ai_error_total.labels(error_type=type(e).__name__).inc()

                raise

        return wrapper
    return decorator


def record_collision(severity: str, primary_cause: str):
    """记录碰撞检测"""
    collision_detected_total.labels(
        severity=severity,
        primary_cause=primary_cause
    ).inc()


def record_video_processed(status: str):
    """记录视频处理"""
    video_processed_total.labels(status=status).inc()


def record_frame_processed(camera_id: int):
    """记录帧处理"""
    frame_processed_total.labels(camera_id=str(camera_id)).inc()


def update_active_tracks(count: int):
    """更新活跃跟踪对象数"""
    active_tracks_gauge.set(count)


def set_model_loaded(model_name: str, loaded: bool):
    """设置模型加载状态"""
    model_loaded_gauge.labels(model_name=model_name).set(1 if loaded else 0)


def update_fps(camera_id: int, fps: float):
    """更新FPS"""
    ai_fps_gauge.labels(camera_id=str(camera_id)).set(fps)


def set_service_info(mode: str, model_path: str, device: str):
    """设置服务信息"""
    ai_service_info.info({
        'mode': mode,
        'model_path': model_path,
        'device': device
    })


class MetricsCollector:
    """指标收集器"""

    def __init__(self):
        self.frame_times = []
        self.max_samples = 100

    def add_frame_time(self, camera_id: int, processing_time: float):
        """添加帧处理时间"""
        self.frame_times.append((camera_id, processing_time, time.time()))

        # 保持最近N个样本
        if len(self.frame_times) > self.max_samples:
            self.frame_times.pop(0)

        # 计算FPS
        recent_times = [t for cid, t, _ in self.frame_times[-30:] if cid == camera_id]
        if recent_times:
            avg_time = sum(recent_times) / len(recent_times)
            fps = 1.0 / avg_time if avg_time > 0 else 0
            update_fps(camera_id, fps)

    def get_stats(self) -> dict:
        """获取统计信息"""
        if not self.frame_times:
            return {}

        times = [t for _, t, _ in self.frame_times]
        return {
            'avg_processing_time': sum(times) / len(times),
            'min_processing_time': min(times),
            'max_processing_time': max(times),
            'total_frames': len(self.frame_times)
        }


# 全局指标收集器
metrics_collector = MetricsCollector()
