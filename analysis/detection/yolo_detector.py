"""
YOLOv8m目标检测器
"""
import torch
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional
import cv2


class YOLODetector:
    """YOLOv8m检测器，用于检测叉车、人员、货架、货物"""

    def __init__(self, model_path: str, conf_threshold: float = 0.5, device: str = 'cuda'):
        """
        初始化YOLO检测器

        Args:
            model_path: YOLO模型路径
            conf_threshold: 置信度阈值
            device: 运行设备 ('cuda' 或 'cpu')
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.conf_threshold = conf_threshold

        # 类别映射
        self.class_names = {
            0: 'forklift',
            1: 'person',
            2: 'shelf',
            3: 'cargo'
        }

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        对单帧图像进行目标检测

        Args:
            frame: 输入图像 (H, W, 3)

        Returns:
            检测结果列表，每个元素包含:
                - bbox: [x1, y1, x2, y2]
                - confidence: 置信度
                - class_id: 类别ID
                - class_name: 类别名称
        """
        results = self.model(frame, conf=self.conf_threshold, verbose=False)

        detections = []
        for result in results:
            boxes = result.boxes
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())

                detections.append({
                    'bbox': bbox.tolist(),
                    'confidence': conf,
                    'class_id': cls_id,
                    'class_name': self.class_names.get(cls_id, 'unknown')
                })

        return detections

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        批量检测

        Args:
            frames: 图像列表

        Returns:
            每帧的检测结果列表
        """
        results = self.model(frames, conf=self.conf_threshold, verbose=False)

        batch_detections = []
        for result in results:
            frame_detections = []
            boxes = result.boxes
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())

                frame_detections.append({
                    'bbox': bbox.tolist(),
                    'confidence': conf,
                    'class_id': cls_id,
                    'class_name': self.class_names.get(cls_id, 'unknown')
                })
            batch_detections.append(frame_detections)

        return batch_detections

    def extract_features(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        提取检测特征向量供融合网络使用

        Args:
            frame: 输入图像
            detections: 检测结果

        Returns:
            特征向量 (N, feature_dim)
        """
        features = []

        for det in detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)

            # 裁剪目标区域
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # 调整大小并归一化
            roi_resized = cv2.resize(roi, (64, 64))
            roi_normalized = roi_resized.astype(np.float32) / 255.0

            # 展平为特征向量
            feature = roi_normalized.flatten()

            # 添加空间特征
            cx = (x1 + x2) / 2 / frame.shape[1]
            cy = (y1 + y2) / 2 / frame.shape[0]
            w = (x2 - x1) / frame.shape[1]
            h = (y2 - y1) / frame.shape[0]
            spatial_feat = np.array([cx, cy, w, h, det['confidence']])

            # 拼接特征
            combined_feat = np.concatenate([feature, spatial_feat])
            features.append(combined_feat)

        if len(features) == 0:
            return np.zeros((0, 64*64*3 + 5))

        return np.array(features)
