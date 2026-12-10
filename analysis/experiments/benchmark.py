"""
性能基准测试模块
测试系统在不同场景下的性能表现
"""

import numpy as np
import torch
import time
import psutil
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkScenario:
    """基准测试场景"""
    name: str
    description: str
    video_resolution: Tuple[int, int]  # (width, height)
    fps: int
    duration: int  # seconds
    num_objects: int  # 场景中的对象数量
    complexity: str  # low, medium, high


@dataclass
class BenchmarkResult:
    """基准测试结果"""
    scenario: BenchmarkScenario

    # 性能指标
    avg_fps: float
    min_fps: float
    max_fps: float

    # 延迟指标
    avg_latency: float  # ms
    p50_latency: float
    p95_latency: float
    p99_latency: float

    # 资源占用
    avg_cpu_usage: float  # %
    peak_cpu_usage: float
    avg_memory_mb: float
    peak_memory_mb: float
    avg_gpu_usage: float  # %
    avg_gpu_memory_mb: float

    # 吞吐量
    throughput: float  # frames per second

    # 是否满足要求
    meets_requirements: bool


class PerformanceBenchmark:
    """性能基准测试"""

    def __init__(
        self,
        model,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        target_latency: float = 15.0,  # 目标延迟（秒）
        min_fps: float = 1.0
    ):
        """
        初始化基准测试

        Args:
            model: 待测试模型
            device: 设备
            target_latency: 目标延迟（秒）
            min_fps: 最小FPS要求
        """
        self.model = model.to(device)
        self.device = device
        self.target_latency = target_latency
        self.min_fps = min_fps

        self.results: List[BenchmarkResult] = []

    def define_scenarios(self) -> List[BenchmarkScenario]:
        """定义测试场景"""
        scenarios = []

        # 1. 低复杂度场景
        scenarios.append(BenchmarkScenario(
            name="low_complexity",
            description="低复杂度：单个叉车，空旷环境",
            video_resolution=(1280, 720),
            fps=30,
            duration=60,
            num_objects=1,
            complexity="low"
        ))

        # 2. 中等复杂度场景
        scenarios.append(BenchmarkScenario(
            name="medium_complexity",
            description="中等复杂度：2-3个叉车，少量行人",
            video_resolution=(1920, 1080),
            fps=30,
            duration=60,
            num_objects=5,
            complexity="medium"
        ))

        # 3. 高复杂度场景
        scenarios.append(BenchmarkScenario(
            name="high_complexity",
            description="高复杂度：多个叉车，多个行人，拥挤环境",
            video_resolution=(1920, 1080),
            fps=30,
            duration=60,
            num_objects=15,
            complexity="high"
        ))

        # 4. 高分辨率场景
        scenarios.append(BenchmarkScenario(
            name="high_resolution",
            description="高分辨率：4K视频",
            video_resolution=(3840, 2160),
            fps=30,
            duration=30,
            num_objects=5,
            complexity="medium"
        ))

        # 5. 低分辨率场景
        scenarios.append(BenchmarkScenario(
            name="low_resolution",
            description="低分辨率：720p视频",
            video_resolution=(1280, 720),
            fps=30,
            duration=60,
            num_objects=5,
            complexity="medium"
        ))

        # 6. 高帧率场景
        scenarios.append(BenchmarkScenario(
            name="high_fps",
            description="高帧率：60fps",
            video_resolution=(1920, 1080),
            fps=60,
            duration=30,
            num_objects=5,
            complexity="medium"
        ))

        # 7. 实时处理场景
        scenarios.append(BenchmarkScenario(
            name="realtime",
            description="实时处理：模拟实际部署环境",
            video_resolution=(1920, 1080),
            fps=30,
            duration=300,  # 5分钟
            num_objects=8,
            complexity="high"
        ))

        return scenarios

    def run_benchmark(
        self,
        scenario: BenchmarkScenario,
        test_data: Optional[torch.Tensor] = None
    ) -> BenchmarkResult:
        """
        运行单个基准测试

        Args:
            scenario: 测试场景
            test_data: 测试数据（如果为None则生成模拟数据）

        Returns:
            测试结果
        """
        logger.info(f"运行基准测试: {scenario.name} - {scenario.description}")

        self.model.eval()

        # 生成或使用测试数据
        if test_data is None:
            test_data = self._generate_test_data(scenario)

        # 预热
        self._warmup(test_data[:10])

        # 性能监控
        latencies = []
        fps_values = []
        cpu_usages = []
        memory_usages = []
        gpu_usages = []
        gpu_memory_usages = []

        process = psutil.Process()
        num_frames = scenario.fps * scenario.duration

        # 运行测试
        with torch.no_grad():
            for i in range(num_frames):
                # 获取单帧数据
                frame_idx = i % len(test_data)
                frame = test_data[frame_idx:frame_idx+1].to(self.device)

                # 测量延迟
                start_time = time.time()

                # CPU使用率
                cpu_before = psutil.cpu_percent(interval=None)
                mem_before = process.memory_info().rss / 1024 / 1024  # MB

                # 推理
                output = self.model(frame)

                # 同步GPU（如果使用）
                if self.device == 'cuda':
                    torch.cuda.synchronize()

                end_time = time.time()
                latency = (end_time - start_time) * 1000  # ms

                # 资源使用
                cpu_after = psutil.cpu_percent(interval=None)
                mem_after = process.memory_info().rss / 1024 / 1024

                latencies.append(latency)
                fps_values.append(1000.0 / latency if latency > 0 else 0)
                cpu_usages.append((cpu_before + cpu_after) / 2)
                memory_usages.append(mem_after)

                # GPU使用率
                if torch.cuda.is_available():
                    gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
                    gpu_memory_usages.append(gpu_memory)
                    # 注意：获取GPU使用率需要nvidia-smi或pynvml
                    gpu_usages.append(0.0)  # 占位

                # 每100帧打印进度
                if (i + 1) % 100 == 0:
                    logger.info(f"进度: {i+1}/{num_frames} 帧")

        # 计算统计指标
        latencies = np.array(latencies)
        fps_values = np.array(fps_values)

        avg_latency = np.mean(latencies)
        p50_latency = np.percentile(latencies, 50)
        p95_latency = np.percentile(latencies, 95)
        p99_latency = np.percentile(latencies, 99)

        avg_fps = np.mean(fps_values)
        min_fps = np.min(fps_values)
        max_fps = np.max(fps_values)

        avg_cpu = np.mean(cpu_usages)
        peak_cpu = np.max(cpu_usages)
        avg_memory = np.mean(memory_usages)
        peak_memory = np.max(memory_usages)

        avg_gpu = np.mean(gpu_usages) if gpu_usages else 0.0
        avg_gpu_memory = np.mean(gpu_memory_usages) if gpu_memory_usages else 0.0

        throughput = num_frames / scenario.duration

        # 检查是否满足要求
        # 要求：平均延迟 <= 15秒，最小FPS >= 1
        meets_requirements = (
            avg_latency / 1000.0 <= self.target_latency and
            min_fps >= self.min_fps
        )

        result = BenchmarkResult(
            scenario=scenario,
            avg_fps=avg_fps,
            min_fps=min_fps,
            max_fps=max_fps,
            avg_latency=avg_latency,
            p50_latency=p50_latency,
            p95_latency=p95_latency,
            p99_latency=p99_latency,
            avg_cpu_usage=avg_cpu,
            peak_cpu_usage=peak_cpu,
            avg_memory_mb=avg_memory,
            peak_memory_mb=peak_memory,
            avg_gpu_usage=avg_gpu,
            avg_gpu_memory_mb=avg_gpu_memory,
            throughput=throughput,
            meets_requirements=meets_requirements
        )

        return result

    def run_all_benchmarks(
        self,
        test_data_dict: Optional[Dict[str, torch.Tensor]] = None
    ) -> List[BenchmarkResult]:
        """
        运行所有基准测试

        Args:
            test_data_dict: 各场景的测试数据字典

        Returns:
            所有测试结果
        """
        scenarios = self.define_scenarios()
        self.results = []

        for scenario in scenarios:
            test_data = None
            if test_data_dict and scenario.name in test_data_dict:
                test_data = test_data_dict[scenario.name]

            result = self.run_benchmark(scenario, test_data)
            self.results.append(result)

            status = "✓" if result.meets_requirements else "✗"
            logger.info(
                f"{status} {scenario.name}: "
                f"Latency={result.avg_latency:.2f}ms, "
                f"FPS={result.avg_fps:.2f}, "
                f"Memory={result.avg_memory_mb:.2f}MB"
            )

        return self.results

    def _warmup(self, data: torch.Tensor, num_iterations: int = 10):
        """预热模型"""
        logger.info("预热模型...")
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = self.model(data.to(self.device))
                if self.device == 'cuda':
                    torch.cuda.synchronize()

    def _generate_test_data(
        self,
        scenario: BenchmarkScenario,
        batch_size: int = 1
    ) -> torch.Tensor:
        """生成模拟测试数据"""
        # 生成随机视频帧数据
        # 格式: [batch, channels, height, width]
        num_samples = min(100, scenario.fps * 10)  # 最多10秒的数据

        data = torch.randn(
            num_samples,
            3,  # RGB
            scenario.video_resolution[1],
            scenario.video_resolution[0]
        )

        return data

    def generate_report(self, output_path: str):
        """生成基准测试报告"""
        if not self.results:
            raise ValueError("没有测试结果")

        report = []
        report.append("=" * 80)
        report.append("性能基准测试报告")
        report.append("=" * 80)
        report.append("")

        # 汇总表格
        report.append("测试结果汇总:")
        report.append("-" * 80)
        report.append(
            f"{'场景':<20} {'延迟(ms)':<12} {'FPS':<10} "
            f"{'内存(MB)':<12} {'满足要求':<10}"
        )
        report.append("-" * 80)

        for result in self.results:
            status = "✓" if result.meets_requirements else "✗"
            report.append(
                f"{result.scenario.name:<20} "
                f"{result.avg_latency:<12.2f} "
                f"{result.avg_fps:<10.2f} "
                f"{result.avg_memory_mb:<12.2f} "
                f"{status:<10}"
            )

        report.append("")
        report.append("=" * 80)
        report.append("详细分析:")
        report.append("=" * 80)

        for result in self.results:
            report.append("")
            report.append(f"场景: {result.scenario.name}")
            report.append(f"描述: {result.scenario.description}")
            report.append(f"分辨率: {result.scenario.video_resolution[0]}x{result.scenario.video_resolution[1]}")
            report.append(f"帧率: {result.scenario.fps} fps")
            report.append("")
            report.append("性能指标:")
            report.append(f"  平均延迟: {result.avg_latency:.2f} ms")
            report.append(f"  P50延迟: {result.p50_latency:.2f} ms")
            report.append(f"  P95延迟: {result.p95_latency:.2f} ms")
            report.append(f"  P99延迟: {result.p99_latency:.2f} ms")
            report.append(f"  平均FPS: {result.avg_fps:.2f}")
            report.append(f"  最小FPS: {result.min_fps:.2f}")
            report.append(f"  最大FPS: {result.max_fps:.2f}")
            report.append(f"  吞吐量: {result.throughput:.2f} frames/s")
            report.append("")
            report.append("资源占用:")
            report.append(f"  平均CPU: {result.avg_cpu_usage:.2f}%")
            report.append(f"  峰值CPU: {result.peak_cpu_usage:.2f}%")
            report.append(f"  平均内存: {result.avg_memory_mb:.2f} MB")
            report.append(f"  峰值内存: {result.peak_memory_mb:.2f} MB")
            if result.avg_gpu_memory_mb > 0:
                report.append(f"  GPU内存: {result.avg_gpu_memory_mb:.2f} MB")
            report.append("")
            report.append(f"满足要求: {'是' if result.meets_requirements else '否'}")
            report.append("-" * 80)

        # 总结
        report.append("")
        report.append("=" * 80)
        report.append("总结:")
        report.append("=" * 80)

        passed = sum(1 for r in self.results if r.meets_requirements)
        total = len(self.results)
        report.append(f"通过测试: {passed}/{total} ({passed/total*100:.1f}%)")

        # 最佳/最差场景
        best_latency = min(self.results, key=lambda x: x.avg_latency)
        worst_latency = max(self.results, key=lambda x: x.avg_latency)
        report.append(f"最低延迟场景: {best_latency.scenario.name} ({best_latency.avg_latency:.2f}ms)")
        report.append(f"最高延迟场景: {worst_latency.scenario.name} ({worst_latency.avg_latency:.2f}ms)")

        best_fps = max(self.results, key=lambda x: x.avg_fps)
        report.append(f"最高FPS场景: {best_fps.scenario.name} ({best_fps.avg_fps:.2f})")

        report.append("")
        report.append("=" * 80)

        # 保存报告
        report_text = "\n".join(report)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        logger.info(f"基准测试报告已保存到: {output_path}")

        return report_text

    def save_results(self, output_path: str):
        """保存测试结果为JSON"""
        results_dict = []

        for result in self.results:
            results_dict.append({
                'scenario': {
                    'name': result.scenario.name,
                    'description': result.scenario.description,
                    'resolution': result.scenario.video_resolution,
                    'fps': result.scenario.fps,
                    'duration': result.scenario.duration,
                    'num_objects': result.scenario.num_objects,
                    'complexity': result.scenario.complexity,
                },
                'performance': {
                    'avg_fps': result.avg_fps,
                    'min_fps': result.min_fps,
                    'max_fps': result.max_fps,
                    'avg_latency_ms': result.avg_latency,
                    'p50_latency_ms': result.p50_latency,
                    'p95_latency_ms': result.p95_latency,
                    'p99_latency_ms': result.p99_latency,
                    'throughput': result.throughput,
                },
                'resources': {
                    'avg_cpu_usage': result.avg_cpu_usage,
                    'peak_cpu_usage': result.peak_cpu_usage,
                    'avg_memory_mb': result.avg_memory_mb,
                    'peak_memory_mb': result.peak_memory_mb,
                    'avg_gpu_usage': result.avg_gpu_usage,
                    'avg_gpu_memory_mb': result.avg_gpu_memory_mb,
                },
                'meets_requirements': result.meets_requirements
            })

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"测试结果已保存到: {output_path}")
