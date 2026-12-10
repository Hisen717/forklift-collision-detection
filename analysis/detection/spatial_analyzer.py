"""
空间关系分析器
计算目标间的距离、相对速度、碰撞角度等特征
"""
import numpy as np
from typing import List, Dict, Tuple, Optional


class SpatialAnalyzer:
    """分析检测目标之间的空间关系"""

    def __init__(self, frame_width: int, frame_height: int, fps: float = 30.0):
        """
        初始化空间分析器

        Args:
            frame_width: 视频帧宽度
            frame_height: 视频帧高度
            fps: 视频帧率
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        self.prev_positions = {}

    def calculate_distance(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        计算两个边界框中心点之间的欧氏距离

        Args:
            bbox1: [x1, y1, x2, y2]
            bbox2: [x1, y1, x2, y2]

        Returns:
            归一化距离 (0-1)
        """
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2

        dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
        # 归一化到图像对角线长度
        diag = np.sqrt(self.frame_width**2 + self.frame_height**2)
        return dist / diag

    def calculate_relative_velocity(self, track_id: int, current_bbox: List[float]) -> Tuple[float, float]:
        """
        计算目标的相对速度

        Args:
            track_id: 跟踪ID
            current_bbox: 当前边界框

        Returns:
            (vx, vy) 归一化速度
        """
        cx = (current_bbox[0] + current_bbox[2]) / 2
        cy = (current_bbox[1] + current_bbox[3]) / 2

        if track_id in self.prev_positions:
            prev_cx, prev_cy = self.prev_positions[track_id]
            vx = (cx - prev_cx) / self.frame_width * self.fps
            vy = (cy - prev_cy) / self.frame_height * self.fps
        else:
            vx, vy = 0.0, 0.0

        self.prev_positions[track_id] = (cx, cy)
        return vx, vy

    def calculate_collision_angle(self, bbox1: List[float], bbox2: List[float],
                                   vel1: Tuple[float, float], vel2: Tuple[float, float]) -> float:
        """
        计算两个目标的碰撞角度

        Args:
            bbox1: 目标1边界框
            bbox2: 目标2边界框
            vel1: 目标1速度 (vx, vy)
            vel2: 目标2速度 (vx, vy)

        Returns:
            碰撞角度 (弧度)
        """
        # 计算相对速度向量
        rel_vx = vel1[0] - vel2[0]
        rel_vy = vel1[1] - vel2[1]

        # 计算位置向量
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2

        pos_x = cx2 - cx1
        pos_y = cy2 - cy1

        # 计算夹角
        dot_product = rel_vx * pos_x + rel_vy * pos_y
        mag_vel = np.sqrt(rel_vx**2 + rel_vy**2) + 1e-6
        mag_pos = np.sqrt(pos_x**2 + pos_y**2) + 1e-6

        cos_angle = dot_product / (mag_vel * mag_pos)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)

        return angle

    def calculate_time_to_collision(self, bbox1: List[float], bbox2: List[float],
                                     vel1: Tuple[float, float], vel2: Tuple[float, float]) -> float:
        """
        估算碰撞时间 (TTC)

        Args:
            bbox1: 目标1边界框
            bbox2: 目标2边界框
            vel1: 目标1速度
            vel2: 目标2速度

        Returns:
            预计碰撞时间 (秒)，如果不会碰撞返回inf
        """
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2

        rel_vx = vel1[0] - vel2[0]
        rel_vy = vel1[1] - vel2[1]

        rel_speed = np.sqrt(rel_vx**2 + rel_vy**2)
        if rel_speed < 1e-6:
            return np.inf

        distance = np.sqrt((cx2 - cx1)**2 + (cy2 - cy1)**2)

        # 检查是否在接近
        pos_x = cx2 - cx1
        pos_y = cy2 - cy1
        dot_product = rel_vx * pos_x + rel_vy * pos_y

        if dot_product <= 0:
            return np.inf

        ttc = distance / rel_speed
        return ttc

    def analyze_pair(self, det1: Dict, det2: Dict, track_id1: int, track_id2: int) -> Dict:
        """
        分析一对目标的空间关系

        Args:
            det1: 检测结果1
            det2: 检测结果2
            track_id1: 跟踪ID1
            track_id2: 跟踪ID2

        Returns:
            空间关系特征字典
        """
        bbox1 = det1['bbox']
        bbox2 = det2['bbox']

        vel1 = self.calculate_relative_velocity(track_id1, bbox1)
        vel2 = self.calculate_relative_velocity(track_id2, bbox2)

        distance = self.calculate_distance(bbox1, bbox2)
        angle = self.calculate_collision_angle(bbox1, bbox2, vel1, vel2)
        ttc = self.calculate_time_to_collision(bbox1, bbox2, vel1, vel2)

        return {
            'distance': distance,
            'relative_velocity': (vel1[0] - vel2[0], vel1[1] - vel2[1]),
            'collision_angle': angle,
            'time_to_collision': ttc,
            'velocity_1': vel1,
            'velocity_2': vel2
        }

    def extract_spatial_features(self, detections: List[Dict], tracks: List[Dict]) -> np.ndarray:
        """
        提取所有目标对的空间特征

        Args:
            detections: 检测结果列表
            tracks: 跟踪结果列表

        Returns:
            空间特征矩阵 (N_pairs, feature_dim)
        """
        features = []

        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                if i >= len(tracks) or j >= len(tracks):
                    continue

                spatial_feat = self.analyze_pair(
                    detections[i], detections[j],
                    tracks[i]['track_id'], tracks[j]['track_id']
                )

                # 构建特征向量
                feat_vec = [
                    spatial_feat['distance'],
                    spatial_feat['relative_velocity'][0],
                    spatial_feat['relative_velocity'][1],
                    spatial_feat['collision_angle'],
                    1.0 / (spatial_feat['time_to_collision'] + 1e-6),
                    detections[i]['class_id'],
                    detections[j]['class_id']
                ]

                features.append(feat_vec)

        if len(features) == 0:
            return np.zeros((0, 7))

        return np.array(features)

    def reset(self):
        """重置历史位置信息"""
        self.prev_positions = {}
