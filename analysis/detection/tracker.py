"""
DeepSORT目标跟踪器
"""
import numpy as np
from typing import List, Dict, Tuple
from collections import deque


class KalmanFilter:
    """简化的卡尔曼滤波器用于目标跟踪"""

    def __init__(self):
        # 状态: [cx, cy, w, h, vx, vy]
        self.state = np.zeros(6)
        self.covariance = np.eye(6) * 10

        # 状态转移矩阵
        self.F = np.eye(6)
        self.F[0, 4] = 1  # cx += vx
        self.F[1, 5] = 1  # cy += vy

        # 观测矩阵
        self.H = np.eye(4, 6)

        # 过程噪声
        self.Q = np.eye(6) * 0.1

        # 观测噪声
        self.R = np.eye(4) * 1

    def predict(self):
        """预测下一状态"""
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q
        return self.state[:4]

    def update(self, measurement: np.ndarray):
        """更新状态"""
        y = measurement - self.H @ self.state
        S = self.H @ self.covariance @ self.H.T + self.R
        K = self.covariance @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ y
        self.covariance = (np.eye(6) - K @ self.H) @ self.covariance


class Track:
    """单个跟踪轨迹"""

    def __init__(self, track_id: int, bbox: List[float], class_id: int, confidence: float):
        self.track_id = track_id
        self.class_id = class_id
        self.confidence = confidence
        self.age = 0
        self.hits = 1
        self.time_since_update = 0

        # 初始化卡尔曼滤波器
        self.kf = KalmanFilter()
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        self.kf.state[:4] = [cx, cy, w, h]

        # 特征历史
        self.feature_history = deque(maxlen=30)

    def predict(self):
        """预测下一位置"""
        self.age += 1
        self.time_since_update += 1
        pred = self.kf.predict()
        return self._to_bbox(pred)

    def update(self, bbox: List[float], confidence: float):
        """更新轨迹"""
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]

        self.kf.update(np.array([cx, cy, w, h]))
        self.confidence = confidence
        self.hits += 1
        self.time_since_update = 0

    def get_state(self) -> List[float]:
        """获取当前状态"""
        return self._to_bbox(self.kf.state[:4])

    def _to_bbox(self, state: np.ndarray) -> List[float]:
        """将状态转换为边界框"""
        cx, cy, w, h = state
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return [x1, y1, x2, y2]


class DeepSORTTracker:
    """DeepSORT跟踪器"""

    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        """
        初始化跟踪器

        Args:
            max_age: 最大丢失帧数
            min_hits: 最小命中次数
            iou_threshold: IOU匹配阈值
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []
        self.next_id = 1

    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        更新跟踪器

        Args:
            detections: 检测结果列表

        Returns:
            跟踪结果列表
        """
        # 预测所有轨迹
        for track in self.tracks:
            track.predict()

        # 匹配检测和轨迹
        matched, unmatched_dets, unmatched_trks = self._match(detections)

        # 更新匹配的轨迹
        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(
                detections[det_idx]['bbox'],
                detections[det_idx]['confidence']
            )

        # 创建新轨迹
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            new_track = Track(self.next_id, det['bbox'], det['class_id'], det['confidence'])
            self.tracks.append(new_track)
            self.next_id += 1

        # 删除旧轨迹
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 返回有效轨迹
        results = []
        for track in self.tracks:
            if track.hits >= self.min_hits or track.age <= self.min_hits:
                results.append({
                    'track_id': track.track_id,
                    'bbox': track.get_state(),
                    'class_id': track.class_id,
                    'confidence': track.confidence
                })

        return results

    def _match(self, detections: List[Dict]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        匹配检测和轨迹

        Returns:
            (matched_pairs, unmatched_detections, unmatched_tracks)
        """
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []

        # 计算IOU矩阵
        iou_matrix = np.zeros((len(detections), len(self.tracks)))
        for d, det in enumerate(detections):
            for t, track in enumerate(self.tracks):
                iou_matrix[d, t] = self._iou(det['bbox'], track.get_state())

        # 贪心匹配
        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_trks = list(range(len(self.tracks)))

        while iou_matrix.size > 0 and iou_matrix.max() > self.iou_threshold:
            max_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            det_idx, trk_idx = max_idx

            matched.append((unmatched_dets[det_idx], unmatched_trks[trk_idx]))

            iou_matrix = np.delete(iou_matrix, det_idx, axis=0)
            del unmatched_dets[det_idx]

            iou_matrix = np.delete(iou_matrix, trk_idx, axis=1)
            del unmatched_trks[trk_idx]

        return matched, unmatched_dets, unmatched_trks

    def _iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """计算IOU"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        inter_area = max(0, x2 - x1) * max(0, y2 - y1)

        bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])

        union_area = bbox1_area + bbox2_area - inter_area

        return inter_area / (union_area + 1e-6)
