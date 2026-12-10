#!/usr/bin/env python3
"""
成本追踪器
实时监控智川云训练成本
"""

import time
import json
from datetime import datetime, timedelta
from pathlib import Path


class CostTracker:
    """训练成本追踪器"""

    def __init__(self, cost_per_hour=0.99, max_cost=500.0):
        """
        初始化成本追踪器

        Args:
            cost_per_hour: 每小时成本（元）
            max_cost: 最大预算（元）
        """
        self.cost_per_hour = cost_per_hour
        self.max_cost = max_cost
        self.start_time = None
        self.end_time = None
        self.paused_duration = 0
        self.pause_start = None

    def start(self):
        """开始追踪"""
        self.start_time = time.time()
        try:
            print(f"\n💰 成本追踪已启动")
            print(f"   费率: ¥{self.cost_per_hour}/小时")
            print(f"   预算: ¥{self.max_cost}")
        except UnicodeEncodeError:
            print(f"\nCost tracking started")
            print(f"   Rate: CNY {self.cost_per_hour}/hour")
            print(f"   Budget: CNY {self.max_cost}")

    def stop(self):
        """停止追踪"""
        if self.pause_start:
            self.paused_duration += time.time() - self.pause_start
            self.pause_start = None
        self.end_time = time.time()

    def pause(self):
        """暂停追踪（例如验证阶段）"""
        if not self.pause_start:
            self.pause_start = time.time()

    def resume(self):
        """恢复追踪"""
        if self.pause_start:
            self.paused_duration += time.time() - self.pause_start
            self.pause_start = None

    def get_elapsed_time(self):
        """获取已用时间（秒）"""
        if not self.start_time:
            return 0

        end = self.end_time or time.time()
        elapsed = end - self.start_time - self.paused_duration

        if self.pause_start:
            elapsed -= (time.time() - self.pause_start)

        return max(0, elapsed)

    def get_current_cost(self):
        """获取当前成本"""
        hours = self.get_elapsed_time() / 3600
        return hours * self.cost_per_hour

    def get_remaining_budget(self):
        """获取剩余预算"""
        return self.max_cost - self.get_current_cost()

    def get_remaining_time(self):
        """获取剩余可用时间（小时）"""
        remaining_budget = self.get_remaining_budget()
        return remaining_budget / self.cost_per_hour

    def is_budget_exceeded(self):
        """检查是否超预算"""
        return self.get_current_cost() >= self.max_cost

    def get_summary(self):
        """获取成本摘要"""
        elapsed_seconds = self.get_elapsed_time()
        elapsed_hours = elapsed_seconds / 3600
        current_cost = self.get_current_cost()
        remaining_budget = self.get_remaining_budget()

        return {
            'start_time': datetime.fromtimestamp(self.start_time).isoformat() if self.start_time else None,
            'end_time': datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None,
            'duration_seconds': elapsed_seconds,
            'duration_hours': elapsed_hours,
            'cost_per_hour': self.cost_per_hour,
            'total_cost': current_cost,
            'max_cost': self.max_cost,
            'remaining_budget': remaining_budget,
            'remaining_hours': remaining_budget / self.cost_per_hour,
            'budget_used_percent': (current_cost / self.max_cost) * 100
        }

    def print_status(self):
        """打印当���状态"""
        summary = self.get_summary()
        print(f"\n{'='*50}")
        print(f"💰 成本追踪状态")
        print(f"{'='*50}")
        print(f"运行时长: {summary['duration_hours']:.2f} 小时")
        print(f"当前成本: ¥{summary['total_cost']:.2f}")
        print(f"剩余预算: ¥{summary['remaining_budget']:.2f}")
        print(f"预算使用: {summary['budget_used_percent']:.1f}%")
        print(f"剩余时间: {summary['remaining_hours']:.2f} 小时")
        print(f"{'='*50}\n")

    def save_report(self, output_path):
        """保存成本报告"""
        summary = self.get_summary()

        # 添加详细信息
        report = {
            'summary': summary,
            'details': {
                'gpu_type': 'RTX 3090',
                'region': '四川',
                'platform': '智川云 (gpuhome.cc)',
                'generated_at': datetime.now().isoformat()
            }
        }

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"✅ 成本报告已保存: {output_path}")

    def estimate_total_cost(self, epochs_done, total_epochs):
        """估算总成本"""
        if epochs_done == 0:
            return None

        avg_time_per_epoch = self.get_elapsed_time() / epochs_done
        estimated_total_time = avg_time_per_epoch * total_epochs
        estimated_total_hours = estimated_total_time / 3600
        estimated_total_cost = estimated_total_hours * self.cost_per_hour

        return {
            'epochs_done': epochs_done,
            'total_epochs': total_epochs,
            'avg_time_per_epoch': avg_time_per_epoch,
            'estimated_total_time_hours': estimated_total_hours,
            'estimated_total_cost': estimated_total_cost,
            'estimated_remaining_cost': estimated_total_cost - self.get_current_cost(),
            'will_exceed_budget': estimated_total_cost > self.max_cost
        }


if __name__ == '__main__':
    # 测试
    tracker = CostTracker(cost_per_hour=0.99, max_cost=500.0)
    tracker.start()

    print("模拟训练5秒...")
    time.sleep(5)

    tracker.print_status()

    # 估算成本
    estimate = tracker.estimate_total_cost(epochs_done=10, total_epochs=150)
    if estimate:
        print(f"估算总成本: ¥{estimate['estimated_total_cost']:.2f}")
        print(f"是否超预算: {estimate['will_exceed_budget']}")

    tracker.stop()
    tracker.save_report('test_cost_report.json')
