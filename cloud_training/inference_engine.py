#!/usr/bin/env python3
"""
推理脚本 - 使用优化的阈值和多帧碰撞检测
集成YOLO检测、对象跟踪、碰撞检测、严重程度分类
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import logging
from dataclasses import dataclass
import time

try:
    from ultralytics import YOLO
except ImportError:
    print("请先安装ultralytics: pip install ultralytics")
    exit(1)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """检测结果"""
    class_name: str
    confidence: float
    bbox: tuple  # (x1, y1, x2, y2)
    center: tuple  # (cx, cy)


@dataclass
class TrackingObject:
    """跟踪对象"""
    track_id: str
    class_name: str
    positions: List[tuple]
    timestamps: List[float]
    last_seen: float
    confidence: float


@dataclass
class CollisionEvent:
    """碰撞事件"""
    collision_id: str
    timestamp: float
    object1_id: str
    object2_id: str
    distance: float
    severity: str  # low, medium, high
    confidence: float


class SimpleCollisionDetector:
    """简化的碰撞检测器"""

    def __init__(
        self,
        distance_threshold: float = 50.0,
        velocity_threshold: float = 0.5,
        collision_confidence_threshold: float = 0.8
    ):
        self.distance_threshold = distance_threshold
        self.velocity_threshold = velocity_threshold
        self.collision_confidence_threshold = collision_confidence_threshold
        self.tracked_objects: Dict[str, TrackingObject] = {}
        self.next_track_id = 0

    def update(self, detections: List[Detection], timestamp: float) -> List[CollisionEvent]:
        """更新跟踪并检测碰撞"""
        # 更新跟踪
        self._update_tracks(detections, timestamp)

        # 检测碰撞
        collisions = self._detect_collisions(timestamp)

        # 清理旧跟踪
        self._clean_old_tracks(timestamp)

        return collisions

    def _update_tracks(self, detections: List[Detection], timestamp: float):
        """更新对象跟踪"""
        unmatched_detections = list(detections)
        matched_tracks = set()

        # 匹配检测到现有跟踪
        for track_id, track in list(self.tracked_objects.items()):
            if not unmatched_detections:
                break

            min_dist = float('inf')
            best_match = None

            for det in unmatched_detections:
                if det.class_name != track.class_name:
                    continue

                dist = np.sqrt(
                    (det.center[0] - track.positions[-1][0])**2 +
                    (det.center[1] - track.positions[-1][1])**2
                )

                if dist < min_dist and dist < 100:
                    min_dist = dist
                    best_match = det

            if best_match:
                track.positions.append(best_match.center)
                track.timestamps.append(timestamp)
                track.last_seen = timestamp
                track.confidence = best_match.confidence
                unmatched_detections.remove(best_match)
                matched_tracks.add(track_id)

        # 为未匹配的检测创建新跟踪
        for det in unmatched_detections:
            track_id = f"track_{self.next_track_id}"
            self.next_track_id += 1

            track = TrackingObject(
                track_id=track_id,
                class_name=det.class_name,
                positions=[det.center],
                timestamps=[timestamp],
                last_seen=timestamp,
                confidence=det.confidence
            )
            self.tracked_objects[track_id] = track

    def _detect_collisions(self, timestamp: float) -> List[CollisionEvent]:
        """检测碰撞"""
        collisions = []
        track_list = list(self.tracked_objects.values())

        for i in range(len(track_list)):
            for j in range(i + 1, len(track_list)):
                obj1 = track_list[i]
                obj2 = track_list[j]

                # 需要至少2个位置历史
                if len(obj1.positions) < 2 or len(obj2.positions) < 2:
                    continue

                # 计算距离
                distance = np.sqrt(
                    (obj1.positions[-1][0] - obj2.positions[-1][0])**2 +
                    (obj1.positions[-1][1] - obj2.positions[-1][1])**2
                )

                # 检查碰撞
                if distance < self.distance_threshold:
                    # 计算相对速度
                    rel_velocity = self._calculate_relative_velocity(obj1, obj2)

                    if rel_velocity > self.velocity_threshold:
                        # 计算碰撞置信度
                        confidence = self._calculate_collision_confidence(
                            obj1, obj2, distance, rel_velocity
                        )

                        if confidence >= self.collision_confidence_threshold:
                            severity = self._determine_severity(obj1, obj2, rel_velocity)

                            collision = CollisionEvent(
                                collision_id=f"{obj1.track_id}_{obj2.track_id}_{timestamp}",
                                timestamp=timestamp,
                                object1_id=obj1.track_id,
                                object2_id=obj2.track_id,
                                distance=distance,
                                severity=severity,
                                confidence=confidence
                            )
                            collisions.append(collision)
                            logger.warning(
                                f"碰撞检测: {obj1.class_name} vs {obj2.class_name}, "
                                f"严重程度={severity}, 置信度={confidence:.2f}"
                            )

        return collisions

    def _calculate_relative_velocity(self, obj1: TrackingObject, obj2: TrackingObject) -> float:
        """计算相对速度"""
        if len(obj1.positions) < 2 or len(obj2.positions) < 2:
            return 0.0

        dt1 = obj1.timestamps[-1] - obj1.timestamps[-2]
        dt2 = obj2.timestamps[-1] - obj2.timestamps[-2]

        if dt1 <= 0 or dt2 <= 0:
            return 0.0

        v1x = (obj1.positions[-1][0] - obj1.positions[-2][0]) / dt1
        v1y = (obj1.positions[-1][1] - obj1.positions[-2][1]) / dt1
        v2x = (obj2.positions[-1][0] - obj2.positions[-2][0]) / dt2
        v2y = (obj2.positions[-1][1] - obj2.positions[-2][1]) / dt2

        rel_vel = np.sqrt((v1x - v2x)**2 + (v1y - v2y)**2)
        return float(rel_vel)

    def _calculate_collision_confidence(
        self, obj1: TrackingObject, obj2: TrackingObject,
        distance: float, rel_velocity: float
    ) -> float:
        """计算碰撞置信度"""
        dist_factor = 1.0 - (distance / self.distance_threshold)
        vel_factor = min(rel_velocity / 5.0, 1.0)
        conf_factor = (obj1.confidence + obj2.confidence) / 2.0

        confidence = (dist_factor * 0.4 + vel_factor * 0.3 + conf_factor * 0.3)
        return float(np.clip(confidence, 0.0, 1.0))

    def _determine_severity(
        self, obj1: TrackingObject, obj2: TrackingObject, rel_velocity: float
    ) -> str:
        """确定碰撞严重程度"""
        if 'person' in [obj1.class_name, obj2.class_name]:
            return 'high'
        if rel_velocity > 3.0:
            return 'high'
        elif rel_velocity > 1.5:
            return 'medium'
        else:
            return 'low'

    def _clean_old_tracks(self, timestamp: float):
        """清理旧跟踪"""
        max_age = 5.0
        to_remove = [
            track_id for track_id, track in self.tracked_objects.items()
            if timestamp - track.last_seen > max_age
        ]
        for track_id in to_remove:
            del self.tracked_objects[track_id]


class InferenceEngine:
    """推理引擎"""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        device: str = "0"
    ):
        """初始化推理引擎"""
        logger.info(f"加载模型: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        # 初始化碰撞检测器
        self.collision_detector = SimpleCollisionDetector(
            distance_threshold=50.0,
            velocity_threshold=0.5,
            collision_confidence_threshold=0.8
        )

        logger.info(f"推理引擎初始化完成 (conf={conf_threshold}, iou={iou_threshold})")

    def process_frame(self, frame: np.ndarray, timestamp: float) -> Dict:
        """处理单帧"""
        start_time = time.time()

        # 运行YOLO检测
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        # 提取检测结果
        detections = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = results[0].names[cls_id]

                center = ((x1 + x2) / 2, (y1 + y2) / 2)

                detection = Detection(
                    class_name=class_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    center=center
                )
                detections.append(detection)

        # 更新碰撞检测器
        collisions = self.collision_detector.update(detections, timestamp)

        processing_time = time.time() - start_time

        return {
            'timestamp': timestamp,
            'detections': detections,
            'collisions': collisions,
            'processing_time': processing_time,
            'num_detections': len(detections),
            'num_collisions': len(collisions)
        }

    def process_video(self, video_path: str, output_path: Optional[str] = None):
        """处理视频"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        else:
            out = None

        frame_count = 0
        collision_count = 0

        logger.info(f"开始处理视频: {video_path}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_count / fps
            result = self.process_frame(frame, timestamp)

            # 绘制检测结果
            for det in result['detections']:
                x1, y1, x2, y2 = det.bbox
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                label = f"{det.class_name} {det.confidence:.2f}"
                cv2.putText(frame, label, (int(x1), int(y1) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # 绘制碰撞
            for collision in result['collisions']:
                color = (0, 0, 255) if collision.severity == 'high' else (0, 165, 255)
                cv2.putText(frame, f"碰撞! {collision.severity}", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                collision_count += 1

            # 显示统计信息
            info = f"Frame: {frame_count} | Det: {result['num_detections']} | " \
                   f"Collisions: {collision_count} | Time: {result['processing_time']:.3f}s"
            cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if out:
                out.write(frame)

            frame_count += 1

            if frame_count % 30 == 0:
                logger.info(f"已处理 {frame_count} 帧, 检测到 {collision_count} 次碰撞")

        cap.release()
        if out:
            out.release()

        logger.info(f"视频处理完成: {frame_count} 帧, {collision_count} 次碰撞")


def main():
    parser = argparse.ArgumentParser(description='碰撞检测推理')
    parser.add_argument('--model', type=str, required=True, help='模型权重路径')
    parser.add_argument('--video', type=str, required=True, help='输入视频路径')
    parser.add_argument('--output', type=str, default=None, help='输出视频路径')
    parser.add_argument('--conf', type=float, default=0.5, help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.5, help='NMS IOU阈值')
    parser.add_argument('--device', type=str, default='0', help='设备 (0=GPU, cpu=CPU)')

    args = parser.parse_args()

    # 创建推理引擎
    engine = InferenceEngine(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device
    )

    # 处理视频
    engine.process_video(args.video, args.output)


if __name__ == '__main__':
    main()
