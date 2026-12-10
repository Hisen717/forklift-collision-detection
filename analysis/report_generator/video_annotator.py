"""
视频标注模块
在视频上叠加检测框、轨迹、热图等信息
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class VideoAnnotator:
    """视频标注器"""

    def __init__(self):
        self.colors = {
            'forklift': (0, 255, 0),      # 绿色
            'person': (0, 0, 255),         # 红色
            'obstacle': (255, 0, 0),       # 蓝色
            'collision': (0, 0, 255),      # 红色
            'trajectory': (255, 255, 0),   # 青色
        }

    def annotate_video(
        self,
        video_path: str,
        detections: List[Dict],
        output_path: str,
        show_trajectory: bool = True,
        show_heatmap: bool = False,
        collision_frame: Optional[int] = None
    ) -> str:
        """标注视频"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # 轨迹缓存
        trajectories = {}

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 获取当前帧的检测结果
            frame_detections = [d for d in detections if d.get('frame') == frame_idx]

            # 绘制检测框
            for det in frame_detections:
                self._draw_detection(frame, det, frame_idx == collision_frame)

                # 更新轨迹
                if show_trajectory:
                    obj_id = det.get('object_id')
                    if obj_id:
                        if obj_id not in trajectories:
                            trajectories[obj_id] = []
                        center = self._get_bbox_center(det.get('bbox', []))
                        trajectories[obj_id].append(center)

            # 绘制轨迹
            if show_trajectory:
                self._draw_trajectories(frame, trajectories)

            # 绘制热图叠加
            if show_heatmap and frame_idx == collision_frame:
                self._draw_heatmap_overlay(frame, frame_detections)

            # 添加信息面板
            self._draw_info_panel(frame, frame_idx, total_frames, collision_frame)

            # 如果是碰撞帧，添加警告标识
            if frame_idx == collision_frame:
                self._draw_collision_warning(frame)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()

        return output_path

    def _draw_detection(
        self,
        frame: np.ndarray,
        detection: Dict,
        is_collision_frame: bool = False
    ):
        """绘制检测框"""
        bbox = detection.get('bbox', [])
        if len(bbox) != 4:
            return

        x1, y1, x2, y2 = map(int, bbox)
        obj_type = detection.get('type', 'unknown')
        confidence = detection.get('confidence', 0)
        obj_id = detection.get('object_id', '')

        # 选择颜色
        color = self.colors.get(obj_type, (255, 255, 255))
        if is_collision_frame:
            color = self.colors['collision']

        # 绘制边界框
        thickness = 3 if is_collision_frame else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # 绘制标签
        label = f"{obj_type} {obj_id}"
        if confidence > 0:
            label += f" {confidence:.2f}"

        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                     (x1 + label_size[0], y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def _draw_trajectories(self, frame: np.ndarray, trajectories: Dict[str, List[Tuple]]):
        """绘制轨迹"""
        for obj_id, points in trajectories.items():
            if len(points) < 2:
                continue

            # 绘制轨迹线
            for i in range(1, len(points)):
                if points[i-1] and points[i]:
                    cv2.line(frame, points[i-1], points[i],
                            self.colors['trajectory'], 2)

            # 绘制轨迹点
            for point in points[-10:]:  # 只显示最近10个点
                if point:
                    cv2.circle(frame, point, 3, self.colors['trajectory'], -1)

    def _draw_heatmap_overlay(self, frame: np.ndarray, detections: List[Dict]):
        """绘制热图叠加"""
        overlay = np.zeros_like(frame, dtype=np.uint8)

        for det in detections:
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue

            x1, y1, x2, y2 = map(int, bbox)
            risk = det.get('risk_score', 0.5)

            # 根据风险等级设置颜色
            if risk > 0.7:
                color = (0, 0, 255)  # 红色
            elif risk > 0.4:
                color = (0, 165, 255)  # 橙色
            else:
                color = (0, 255, 255)  # 黄色

            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        # 混合叠加
        cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)

    def _draw_info_panel(
        self,
        frame: np.ndarray,
        frame_idx: int,
        total_frames: int,
        collision_frame: Optional[int]
    ):
        """绘制信息面板"""
        h, w = frame.shape[:2]
        panel_height = 80
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (50, 50, 50)

        # 帧信息
        text = f"Frame: {frame_idx}/{total_frames}"
        cv2.putText(panel, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 碰撞帧信息
        if collision_frame is not None:
            offset = frame_idx - collision_frame
            if offset < 0:
                text = f"Collision in {-offset} frames"
                color = (0, 255, 255)
            elif offset == 0:
                text = "COLLISION!"
                color = (0, 0, 255)
            else:
                text = f"After collision: +{offset} frames"
                color = (0, 255, 0)

            cv2.putText(panel, text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # 将面板添加到帧底部
        frame[-panel_height:, :] = panel

    def _draw_collision_warning(self, frame: np.ndarray):
        """绘制碰撞警告"""
        h, w = frame.shape[:2]

        # 绘制红色边框
        cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 10)

        # 绘制警告文字
        text = "COLLISION DETECTED!"
        font_scale = 2.0
        thickness = 4
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                       font_scale, thickness)

        x = (w - text_size[0]) // 2
        y = 60

        # 绘制文字背景
        cv2.rectangle(frame, (x - 10, y - text_size[1] - 10),
                     (x + text_size[0] + 10, y + 10), (0, 0, 255), -1)

        # 绘制文字
        cv2.putText(frame, text, (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    def _get_bbox_center(self, bbox: List[float]) -> Optional[Tuple[int, int]]:
        """获取边界框中心点"""
        if len(bbox) != 4:
            return None

        x1, y1, x2, y2 = bbox
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        return (center_x, center_y)

    def create_comparison_video(
        self,
        original_path: str,
        annotated_path: str,
        output_path: str
    ) -> str:
        """创建对比视频（原始+标注并排显示）"""
        cap_orig = cv2.VideoCapture(original_path)
        cap_anno = cv2.VideoCapture(annotated_path)

        if not cap_orig.isOpened() or not cap_anno.isOpened():
            raise ValueError("无法打开视频文件")

        fps = int(cap_orig.get(cv2.CAP_PROP_FPS))
        width = int(cap_orig.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap_orig.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 输出视频宽度为两倍
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))

        while True:
            ret1, frame1 = cap_orig.read()
            ret2, frame2 = cap_anno.read()

            if not ret1 or not ret2:
                break

            # 添加标签
            cv2.putText(frame1, "Original", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame2, "Annotated", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # 并排拼接
            combined = np.hstack([frame1, frame2])
            out.write(combined)

        cap_orig.release()
        cap_anno.release()
        out.release()

        return output_path
