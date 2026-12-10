"""
可视化模块
生成各类图表和可视化内容
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List, Tuple, Optional
import json
from datetime import datetime, timedelta
import io
import base64


class CollisionVisualizer:
    """碰撞可视化器"""

    def __init__(self):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

    def generate_trajectory_plot(
        self,
        trajectory_data: List[Dict],
        collision_point: Tuple[float, float],
        output_path: Optional[str] = None
    ) -> str:
        """生成轨迹图"""
        fig, ax = plt.subplots(figsize=(12, 8))

        # 绘制轨迹
        for traj in trajectory_data:
            obj_type = traj.get('type', 'unknown')
            points = traj.get('points', [])

            if not points:
                continue

            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]

            color = 'blue' if obj_type == 'forklift' else 'red'
            label = '叉车轨迹' if obj_type == 'forklift' else '行人轨迹'

            ax.plot(x_coords, y_coords, color=color, linewidth=2,
                   marker='o', markersize=4, label=label, alpha=0.7)

            # 标注起点和终点
            ax.scatter(x_coords[0], y_coords[0], color=color, s=100,
                      marker='s', label=f'{label}起点', zorder=5)
            ax.scatter(x_coords[-1], y_coords[-1], color=color, s=100,
                      marker='X', label=f'{label}终点', zorder=5)

        # 标注碰撞点
        ax.scatter(collision_point[0], collision_point[1],
                  color='red', s=300, marker='*',
                  label='碰撞点', zorder=10, edgecolors='black', linewidths=2)

        ax.set_xlabel('X坐标 (米)', fontsize=12)
        ax.set_ylabel('Y坐标 (米)', fontsize=12)
        ax.set_title('碰撞轨迹分析图', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            plt.close()
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            return f"data:image/png;base64,{img_base64}"

    def generate_heatmap(
        self,
        collision_zones: List[Dict],
        warehouse_dims: Tuple[float, float],
        output_path: Optional[str] = None
    ) -> str:
        """生成碰撞热图"""
        fig, ax = plt.subplots(figsize=(14, 10))

        # 创建热图网格
        grid_size = 50
        heatmap = np.zeros((grid_size, grid_size))

        for zone in collision_zones:
            x, y = zone.get('x', 0), zone.get('y', 0)
            intensity = zone.get('intensity', 1)

            # 转换到网格坐标
            grid_x = int((x / warehouse_dims[0]) * grid_size)
            grid_y = int((y / warehouse_dims[1]) * grid_size)

            if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                heatmap[grid_y, grid_x] += intensity

        # 应用高斯模糊
        from scipy.ndimage import gaussian_filter
        heatmap = gaussian_filter(heatmap, sigma=2)

        im = ax.imshow(heatmap, cmap='hot', interpolation='bilinear',
                      origin='lower', extent=[0, warehouse_dims[0], 0, warehouse_dims[1]])

        ax.set_xlabel('X坐标 (米)', fontsize=12)
        ax.set_ylabel('Y坐标 (米)', fontsize=12)
        ax.set_title('碰撞风险热图', fontsize=14, fontweight='bold')

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('风险强度', fontsize=11)

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            plt.close()
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            return f"data:image/png;base64,{img_base64}"

    def generate_timeline_chart(
        self,
        events: List[Dict],
        collision_time: datetime,
        output_path: Optional[str] = None
    ) -> str:
        """生成时序图"""
        fig, ax = plt.subplots(figsize=(14, 6))

        # 按时间排序事件
        sorted_events = sorted(events, key=lambda x: x.get('timestamp', 0))

        for i, event in enumerate(sorted_events):
            time_offset = event.get('time_offset', 0)  # 相对碰撞时间的偏移（秒）
            event_type = event.get('type', 'unknown')
            description = event.get('description', '')

            # 确定颜色
            if time_offset < 0:
                color = 'blue'  # 碰撞前
            elif time_offset == 0:
                color = 'red'  # 碰撞时刻
            else:
                color = 'green'  # 碰撞后

            # 绘制事件点
            ax.scatter(time_offset, i, s=200, color=color, alpha=0.6, zorder=3)

            # 添加标签
            ax.text(time_offset, i, f"  {description}",
                   va='center', ha='left', fontsize=9)

        # 标注碰撞时刻
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2,
                  label='碰撞时刻', alpha=0.7)

        ax.set_xlabel('时间偏移 (秒)', fontsize=12)
        ax.set_ylabel('事件序列', fontsize=12)
        ax.set_title('碰撞时序分析', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3, axis='x')
        ax.set_yticks([])

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            plt.close()
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            return f"data:image/png;base64,{img_base64}"

    def generate_cause_distribution(
        self,
        causes: List[Tuple[str, float]],
        output_path: Optional[str] = None
    ) -> str:
        """生成原因分布图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        labels = [c[0] for c in causes]
        values = [c[1] for c in causes]
        colors = plt.cm.Set3(range(len(causes)))

        # 饼图
        ax1.pie(values, labels=labels, autopct='%1.1f%%',
               colors=colors, startangle=90)
        ax1.set_title('原因分布（饼图）', fontsize=14, fontweight='bold')

        # 条形图
        bars = ax2.barh(labels, values, color=colors)
        ax2.set_xlabel('置信度', fontsize=12)
        ax2.set_title('原因分布（条形图）', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 1)

        # 添加数值标签
        for bar, value in zip(bars, values):
            width = bar.get_width()
            ax2.text(width, bar.get_y() + bar.get_height()/2,
                    f'{value:.2%}', ha='left', va='center', fontsize=10)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            plt.close()
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            return f"data:image/png;base64,{img_base64}"

    def generate_risk_radar(
        self,
        risk_factors: Dict[str, float],
        output_path: Optional[str] = None
    ) -> str:
        """生成风险雷达图"""
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

        categories = list(risk_factors.keys())
        values = list(risk_factors.values())

        # 闭合图形
        values += values[:1]
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]

        ax.plot(angles, values, 'o-', linewidth=2, color='red', alpha=0.7)
        ax.fill(angles, values, alpha=0.25, color='red')
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_title('风险因素雷达图', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True)

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            plt.close()
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            return f"data:image/png;base64,{img_base64}"
