"""
检测集成管道
整合YOLO检测、DeepSORT跟踪、空间分析和可视化
"""
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from .yolo_detector import YOLODetector
from .tracker import DeepSORTTracker
from .spatial_analyzer import SpatialAnalyzer
from .visualizer import DetectionVisualizer


class DetectionPipeline:
    """完整的检测分析管道"""

    def __init__(self, model_path: str, conf_threshold: float = 0.5,
                 device: str = 'cuda', enable_tracking: bool = True):
        """
        初始化检测管道

        Args:
            model_path: YOLO模型路径
            conf_threshold: 检测置信度阈值
            device: 运行设备
            enable_tracking: 是否启用跟踪
        """
        self.detector = YOLODetector(model_path, conf_threshold, device)
        self.tracker = DeepSORTTracker() if enable_tracking else None
        self.spatial_analyzer = None
        self.visualizer = DetectionVisualizer()
        self.enable_tracking = enable_tracking

    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        处理单帧图像

        Args:
            frame: 输入图像

        Returns:
            处理结果字典，包含检测、跟踪、空间特征等
        """
        # 初始化空间分析器（如果还未初始化）
        if self.spatial_analyzer is None:
            h, w = frame.shape[:2]
            self.spatial_analyzer = SpatialAnalyzer(w, h)

        # 目标检测
        detections = self.detector.detect(frame)

        # 目标跟踪
        tracks = None
        if self.enable_tracking and self.tracker is not None:
            tracks = self.tracker.update(detections)

        # 空间关系分析
        spatial_features = None
        if len(detections) > 1:
            if tracks is not None:
                spatial_features = self.spatial_analyzer.extract_spatial_features(
                    detections, tracks
                )
            else:
                # 如果没有跟踪，创建临时ID
                temp_tracks = [{'track_id': i} for i in range(len(detections))]
                spatial_features = self.spatial_analyzer.extract_spatial_features(
                    detections, temp_tracks
                )

        # 提取检测特征
        detection_features = self.detector.extract_features(frame, detections)

        return {
            'detections': detections,
            'tracks': tracks,
            'spatial_features': spatial_features,
            'detection_features': detection_features,
            'frame': frame
        }

    def process_video(self, video_path: str, output_path: Optional[str] = None,
                      visualize: bool = True) -> List[Dict]:
        """
        处理视频文件

        Args:
            video_path: 输入视频路径
            output_path: 输出视频路径（可选）
            visualize: 是否生成可视化视频

        Returns:
            每帧的处理结果列表
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 创建视频写入器
        writer = None
        if output_path and visualize:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        results = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 处理帧
            result = self.process_frame(frame)
            result['frame_idx'] = frame_idx
            results.append(result)

            # 可视化
            if visualize:
                vis_frame = self.visualizer.draw_detections(
                    frame, result['detections'], result['tracks']
                )
                vis_frame = self.visualizer.create_summary_panel(
                    vis_frame, result['detections'], result['tracks']
                )

                if writer is not None:
                    writer.write(vis_frame)

            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()

        return results

    def get_features_for_fusion(self, results: List[Dict]) -> Dict[str, np.ndarray]:
        """
        提取用于融合网络的特征

        Args:
            results: 视频处理结果列表

        Returns:
            特征字典，包含检测特征和空间特征
        """
        detection_features_list = []
        spatial_features_list = []

        for result in results:
            if result['detection_features'] is not None:
                detection_features_list.append(result['detection_features'])

            if result['spatial_features'] is not None:
                spatial_features_list.append(result['spatial_features'])

        # 聚合特征
        features = {}

        if detection_features_list:
            # 对每帧的检测特征取平均或最大池化
            max_objs = max(f.shape[0] for f in detection_features_list)
            padded_features = []
            for f in detection_features_list:
                if f.shape[0] < max_objs:
                    padding = np.zeros((max_objs - f.shape[0], f.shape[1]))
                    f = np.vstack([f, padding])
                padded_features.append(f)

            features['detection_features'] = np.array(padded_features)

        if spatial_features_list:
            # 类似处理空间特征
            max_pairs = max(f.shape[0] for f in spatial_features_list if f.shape[0] > 0)
            if max_pairs > 0:
                padded_features = []
                for f in spatial_features_list:
                    if f.shape[0] == 0:
                        f = np.zeros((max_pairs, 7))
                    elif f.shape[0] < max_pairs:
                        padding = np.zeros((max_pairs - f.shape[0], f.shape[1]))
                        f = np.vstack([f, padding])
                    padded_features.append(f)

                features['spatial_features'] = np.array(padded_features)

        return features

    def reset(self):
        """重置管道状态"""
        if self.tracker is not None:
            self.tracker = DeepSORTTracker()
        if self.spatial_analyzer is not None:
            self.spatial_analyzer.reset()
