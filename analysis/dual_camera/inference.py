"""
双摄像头融合网络推理引擎
"""
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2

from .fusion_network import DualCameraFusionNetwork


class DualCameraInference:
    """双摄像头推理引擎"""

    def __init__(self, model_path: str, device: str = 'cuda',
                 num_classes: int = 24):
        """
        初始化推理引擎

        Args:
            model_path: 模型权重路径
            device: 推理设备
            num_classes: 分类类别数
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.num_classes = num_classes

        # 加载模型
        self.model = DualCameraFusionNetwork(num_classes=num_classes)
        self._load_model(model_path)
        self.model.to(self.device)
        self.model.eval()

        # 类别名称映射（24类碰撞原因）
        self.class_names = self._get_class_names()

    def _load_model(self, model_path: str):
        """加载模型权重"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

    def _get_class_names(self) -> List[str]:
        """获取类别名称"""
        # 24类碰撞原因分类
        return [
            'speeding', 'blind_spot', 'distraction', 'fatigue',
            'improper_turning', 'failure_to_yield', 'following_too_close',
            'improper_backing', 'load_instability', 'mechanical_failure',
            'poor_visibility', 'slippery_surface', 'narrow_aisle',
            'pedestrian_violation', 'equipment_malfunction', 'improper_loading',
            'communication_failure', 'training_deficiency', 'procedure_violation',
            'environmental_hazard', 'simultaneous_operation', 'inadequate_signage',
            'emergency_situation', 'other'
        ]

    def preprocess_video(self, video_path: str, clip_length: int = 16,
                         img_size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
        """
        预处理视频

        Args:
            video_path: 视频路径
            clip_length: 片段长度
            img_size: 图像尺寸

        Returns:
            预处理后的张量 (1, C, T, H, W)
        """
        cap = cv2.VideoCapture(video_path)
        frames = []

        while len(frames) < clip_length:
            ret, frame = cap.read()
            if not ret:
                break

            # 调整大小
            frame = cv2.resize(frame, img_size)
            # BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 归一化
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)

        cap.release()

        # 如果帧数不足，重复最后一帧
        while len(frames) < clip_length:
            frames.append(frames[-1])

        # 转换为张量 (T, H, W, C) -> (C, T, H, W)
        video_tensor = np.array(frames)
        video_tensor = torch.from_numpy(video_tensor).permute(3, 0, 1, 2)
        video_tensor = video_tensor.unsqueeze(0)  # 添加batch维度

        return video_tensor

    def predict(self, view1_path: str, view2_path: str,
                return_features: bool = False) -> Dict:
        """
        对双摄像头视频进行预测

        Args:
            view1_path: 视角1视频路径
            view2_path: 视角2视频路径
            return_features: 是否返回特征

        Returns:
            预测结果字典
        """
        # 预处理视频
        view1 = self.preprocess_video(view1_path).to(self.device)
        view2 = self.preprocess_video(view2_path).to(self.device)

        # 推理
        with torch.no_grad():
            outputs = self.model(view1, view2, return_features=return_features)

        # 解析结果
        logits = outputs['logits']
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()

        result = {
            'predicted_class': pred_class,
            'class_name': self.class_names[pred_class],
            'confidence': confidence,
            'probabilities': probs[0].cpu().numpy()
        }

        if return_features:
            result['features'] = {
                'fused_features': outputs['fused_features'].cpu().numpy(),
                'view1_features': outputs['view1_features'].cpu().numpy(),
                'view2_features': outputs['view2_features'].cpu().numpy()
            }

            if outputs.get('view_weights') is not None:
                result['view_weights'] = outputs['view_weights'].cpu().numpy()

        return result

    def predict_batch(self, video_pairs: List[Tuple[str, str]]) -> List[Dict]:
        """
        批量预测

        Args:
            video_pairs: 视频对列表 [(view1_path, view2_path), ...]

        Returns:
            预测结果列表
        """
        results = []

        for view1_path, view2_path in video_pairs:
            result = self.predict(view1_path, view2_path)
            results.append(result)

        return results

    def get_top_k_predictions(self, view1_path: str, view2_path: str,
                              k: int = 5) -> List[Dict]:
        """
        获取Top-K预测结果

        Args:
            view1_path: 视角1视频路径
            view2_path: 视角2视频路径
            k: 返回前k个结果

        Returns:
            Top-K预测结果列表
        """
        result = self.predict(view1_path, view2_path)
        probs = result['probabilities']

        # 获取Top-K索引
        top_k_indices = np.argsort(probs)[-k:][::-1]

        top_k_results = []
        for idx in top_k_indices:
            top_k_results.append({
                'class_id': int(idx),
                'class_name': self.class_names[idx],
                'confidence': float(probs[idx])
            })

        return top_k_results
