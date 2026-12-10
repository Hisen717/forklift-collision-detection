"""
检测结果可视化器
"""
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple


class DetectionVisualizer:
    """可视化检测和跟踪结果"""

    def __init__(self):
        # 类别颜色映射
        self.colors = {
            'forklift': (0, 255, 0),      # 绿色
            'person': (255, 0, 0),         # 蓝色
            'shelf': (0, 165, 255),        # 橙色
            'cargo': (255, 255, 0)         # 青色
        }

    def draw_detections(self, frame: np.ndarray, detections: List[Dict],
                        tracks: Optional[List[Dict]] = None) -> np.ndarray:
        """
        在图像上绘制检测结果

        Args:
            frame: 输入图像
            detections: 检测结果列表
            tracks: 跟踪结果列表（可选）

        Returns:
            可视化后的图像
        """
        vis_frame = frame.copy()

        # 如果有跟踪结果，使用跟踪结果
        if tracks is not None:
            for track in tracks:
                self._draw_box(vis_frame, track, is_track=True)
        else:
            for det in detections:
                self._draw_box(vis_frame, det, is_track=False)

        return vis_frame

    def draw_spatial_relations(self, frame: np.ndarray, detections: List[Dict],
                                spatial_features: Dict) -> np.ndarray:
        """
        绘制空间关系（距离、速度向量等）

        Args:
            frame: 输入图像
            detections: 检测结果列表
            spatial_features: 空间特征字典

        Returns:
            可视化后的图像
        """
        vis_frame = frame.copy()

        # 绘制检测框
        for det in detections:
            self._draw_box(vis_frame, det, is_track=False)

        # 绘制目标对之间的连线和距离
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                bbox1 = detections[i]['bbox']
                bbox2 = detections[j]['bbox']

                cx1 = int((bbox1[0] + bbox1[2]) / 2)
                cy1 = int((bbox1[1] + bbox1[3]) / 2)
                cx2 = int((bbox2[0] + bbox2[2]) / 2)
                cy2 = int((bbox2[1] + bbox2[3]) / 2)

                # 绘制连线
                cv2.line(vis_frame, (cx1, cy1), (cx2, cy2), (255, 255, 255), 1)

        return vis_frame

    def draw_velocity_vectors(self, frame: np.ndarray, tracks: List[Dict],
                               velocities: Dict[int, Tuple[float, float]]) -> np.ndarray:
        """
        绘制速度向量

        Args:
            frame: 输入图像
            tracks: 跟踪结果列表
            velocities: 跟踪ID到速度的映射

        Returns:
            可视化后的图像
        """
        vis_frame = frame.copy()

        for track in tracks:
            track_id = track['track_id']
            if track_id not in velocities:
                continue

            bbox = track['bbox']
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)

            vx, vy = velocities[track_id]
            # 放大速度向量以便可视化
            scale = 50
            end_x = int(cx + vx * scale)
            end_y = int(cy + vy * scale)

            # 绘制箭头
            cv2.arrowedLine(vis_frame, (cx, cy), (end_x, end_y),
                            (0, 255, 255), 2, tipLength=0.3)

        return vis_frame

    def create_summary_panel(self, frame: np.ndarray, detections: List[Dict],
                             tracks: Optional[List[Dict]] = None) -> np.ndarray:
        """
        创建包含统计信息的面板

        Args:
            frame: 输入图像
            detections: 检测结果列表
            tracks: 跟踪结果列表

        Returns:
            带有信息面板的图像
        """
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]

        # 创建半透明面板
        panel = np.zeros((150, w, 3), dtype=np.uint8)
        panel[:] = (50, 50, 50)

        # 统计各类别数量
        class_counts = {}
        for det in detections:
            class_name = det['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        # 绘制统计信息
        y_offset = 30
        cv2.putText(panel, "Detection Summary:", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        y_offset += 30
        for class_name, count in class_counts.items():
            color = self.colors.get(class_name, (255, 255, 255))
            text = f"{class_name}: {count}"
            cv2.putText(panel, text, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y_offset += 25

        if tracks is not None:
            cv2.putText(panel, f"Active Tracks: {len(tracks)}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 合并面板和图像
        result = np.vstack([vis_frame, panel])
        return result

    def _draw_box(self, frame: np.ndarray, obj: Dict, is_track: bool = False):
        """绘制单个边界框"""
        bbox = obj['bbox']
        x1, y1, x2, y2 = map(int, bbox)

        class_name = obj.get('class_name', 'unknown')
        color = self.colors.get(class_name, (255, 255, 255))

        # 绘制边界框
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 准备标签文本
        if is_track:
            label = f"ID:{obj['track_id']} {class_name}"
        else:
            conf = obj.get('confidence', 0)
            label = f"{class_name} {conf:.2f}"

        # 绘制标签背景
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)

        # 绘制标签文本
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    def save_visualization(self, frame: np.ndarray, output_path: str):
        """保存可视化结果"""
        cv2.imwrite(output_path, frame)
