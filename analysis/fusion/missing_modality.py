"""
缺失模态鲁棒性处理模块
Missing Modality Robustness Module
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import numpy as np


class ModalityDropout(nn.Module):
    """
    模态Dropout - 训练时随机丢弃模态，提高鲁棒性
    """

    def __init__(self, dropout_prob: float = 0.3):
        super().__init__()
        self.dropout_prob = dropout_prob

    def forward(
        self,
        modality_features: Dict[str, torch.Tensor],
        training: bool = True
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        Args:
            modality_features: {'video': [B,T,D], 'sensor': [B,T,D], 'env': [B,D]}
            training: bool - 是否训练模式

        Returns:
            dropped_features: 部分模态可能被置为None
        """
        if not training:
            return modality_features

        dropped = {}
        for modality_name, features in modality_features.items():
            if features is None:
                dropped[modality_name] = None
            else:
                # 以一定概率丢弃整个模态
                if torch.rand(1).item() < self.dropout_prob:
                    dropped[modality_name] = None
                else:
                    dropped[modality_name] = features

        # 确保至少保留一个模态
        if all(v is None for v in dropped.values()):
            # 随机选择一个模态保留
            available_modalities = [k for k, v in modality_features.items() if v is not None]
            if available_modalities:
                keep_modality = np.random.choice(available_modalities)
                dropped[keep_modality] = modality_features[keep_modality]

        return dropped


class ModalityImputation(nn.Module):
    """
    模态插补 - 使用其他模态信息推断缺失模态
    """

    def __init__(
        self,
        d_model: int = 256,
        num_modalities: int = 3
    ):
        super().__init__()
        self.d_model = d_model
        self.num_modalities = num_modalities

        # 为每个模态创建插补网络
        self.imputation_nets = nn.ModuleDict({
            'video': self._create_imputation_net(),
            'sensor': self._create_imputation_net(),
            'env': self._create_imputation_net()
        })

        # 跨模态信息提取
        self.cross_modal_encoder = nn.MultiheadAttention(
            d_model, num_heads=8, dropout=0.1, batch_first=True
        )

    def _create_imputation_net(self) -> nn.Module:
        """创建插补网络"""
        return nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.d_model, self.d_model)
        )

    def forward(
        self,
        modality_features: Dict[str, Optional[torch.Tensor]],
        missing_modalities: List[str]
    ) -> Dict[str, torch.Tensor]:
        """
        插补缺失模态

        Args:
            modality_features: 模态特征字典（部分可能为None）
            missing_modalities: 缺失的模态列表

        Returns:
            imputed_features: 插补后的特征字典
        """
        imputed = modality_features.copy()

        if not missing_modalities:
            return imputed

        # 收集可用模态的特征
        available_features = []
        for modality_name, features in modality_features.items():
            if features is not None and modality_name not in missing_modalities:
                # 统一维度处理
                if len(features.shape) == 2:  # [B, D]
                    features = features.unsqueeze(1)  # [B, 1, D]
                available_features.append(features)

        if not available_features:
            # 没有可用模态，返回零特征
            batch_size = 1
            for modality_name in missing_modalities:
                if modality_name == 'env':
                    imputed[modality_name] = torch.zeros(batch_size, self.d_model)
                else:
                    imputed[modality_name] = torch.zeros(batch_size, 1, self.d_model)
            return imputed

        # 拼接可用特征
        context = torch.cat(available_features, dim=1)  # [B, T_total, D]
        batch_size = context.size(0)

        # 为每个缺失模态生成插补特征
        for modality_name in missing_modalities:
            # 使用跨模态注意力提取相关信息
            query = context.mean(dim=1, keepdim=True)  # [B, 1, D]
            attended, _ = self.cross_modal_encoder(query, context, context)

            # 通过插补网络生成特征
            imputed_feat = self.imputation_nets[modality_name](attended)  # [B, 1, D]

            if modality_name == 'env':
                imputed_feat = imputed_feat.squeeze(1)  # [B, D]

            imputed[modality_name] = imputed_feat

        return imputed


class ModalityConfidenceEstimator(nn.Module):
    """
    模态置信度评估器 - 评估每个模态的可靠性
    """

    def __init__(self, d_model: int = 256):
        super().__init__()

        self.confidence_net = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        评估特征的置信度

        Args:
            features: [B, T, D] or [B, D]

        Returns:
            confidence: [B, 1] - 置信度分数
        """
        # 计算平均特征
        if len(features.shape) == 3:
            avg_features = features.mean(dim=1)  # [B, D]
        else:
            avg_features = features

        # 评估置信度
        confidence = self.confidence_net(avg_features)  # [B, 1]

        return confidence


class RobustMultimodalFusion(nn.Module):
    """
    鲁棒多模态融合 - 处理缺失模态的完整解决方案

    特点：
    1. 训练时模态Dropout
    2. 推理时模态插补
    3. 置信度加权融合
    """

    def __init__(
        self,
        d_model: int = 256,
        num_modalities: int = 3,
        dropout_prob: float = 0.3
    ):
        super().__init__()

        self.d_model = d_model
        self.num_modalities = num_modalities

        # 模态处理模块
        self.modality_dropout = ModalityDropout(dropout_prob)
        self.modality_imputation = ModalityImputation(d_model, num_modalities)

        # 置信度评估器
        self.confidence_estimators = nn.ModuleDict({
            'video': ModalityConfidenceEstimator(d_model),
            'sensor': ModalityConfidenceEstimator(d_model),
            'env': ModalityConfidenceEstimator(d_model)
        })

        # 融合网络
        self.fusion_net = nn.Sequential(
            nn.Linear(d_model * num_modalities, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model)
        )

    def forward(
        self,
        modality_features: Dict[str, Optional[torch.Tensor]],
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        鲁棒融合

        Args:
            modality_features: {'video': [B,T,D], 'sensor': [B,T,D], 'env': [B,D]}
            training: bool

        Returns:
            output: {
                'fused_features': [B, D],
                'confidences': dict,
                'imputed_modalities': list
            }
        """
        # 1. 训练时应用模态Dropout
        if training:
            modality_features = self.modality_dropout(modality_features, training=True)

        # 2. 识别缺失模态
        missing_modalities = [k for k, v in modality_features.items() if v is None]

        # 3. 插补缺失模态
        if missing_modalities:
            modality_features = self.modality_imputation(
                modality_features, missing_modalities
            )

        # 4. 评估每个模态的置信度
        confidences = {}
        pooled_features = {}

        for modality_name, features in modality_features.items():
            if features is not None:
                # 池化时序特征
                if len(features.shape) == 3:
                    pooled = features.mean(dim=1)  # [B, D]
                else:
                    pooled = features

                pooled_features[modality_name] = pooled

                # 评估置信度
                conf = self.confidence_estimators[modality_name](features)
                confidences[modality_name] = conf

                # 如果是插补的模态，降低置信度
                if modality_name in missing_modalities:
                    confidences[modality_name] = conf * 0.5

        # 5. 置信度加权融合
        weighted_features = []
        confidence_weights = []

        for modality_name in ['video', 'sensor', 'env']:
            if modality_name in pooled_features:
                feat = pooled_features[modality_name]
                conf = confidences[modality_name]

                weighted_features.append(feat * conf)
                confidence_weights.append(conf)

        # 拼接所有模态
        if len(weighted_features) < self.num_modalities:
            # 填充缺失模态
            batch_size = weighted_features[0].size(0)
            device = weighted_features[0].device
            while len(weighted_features) < self.num_modalities:
                weighted_features.append(torch.zeros(batch_size, self.d_model, device=device))
                confidence_weights.append(torch.zeros(batch_size, 1, device=device))

        concatenated = torch.cat(weighted_features, dim=-1)  # [B, D*num_modalities]

        # 融合
        fused_features = self.fusion_net(concatenated)  # [B, D]

        return {
            'fused_features': fused_features,
            'confidences': confidences,
            'imputed_modalities': missing_modalities
        }


class ModalityMaskGenerator(nn.Module):
    """
    模态掩码生成器 - 用于训练时模拟各种缺失模态场景
    """

    def __init__(self, num_modalities: int = 3):
        super().__init__()
        self.num_modalities = num_modalities

        # 预定义的缺失模态模式
        self.missing_patterns = [
            [],                    # 所有模态都存在
            ['video'],            # 缺失视频
            ['sensor'],           # 缺失传感器
            ['env'],              # 缺失环境
            ['video', 'sensor'],  # 缺失视频和传感器
            ['video', 'env'],     # 缺失视频和环境
            ['sensor', 'env'],    # 缺失传感器和环境
        ]

    def generate_mask(
        self,
        batch_size: int,
        pattern: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """
        生成模态掩码

        Args:
            batch_size: int
            pattern: str - 'random', 'single', 'double', 'all' 或 None

        Returns:
            masks: {'video': [B], 'sensor': [B], 'env': [B]}
        """
        if pattern is None or pattern == 'random':
            # 随机选择缺失模式
            selected_patterns = [
                np.random.choice(len(self.missing_patterns))
                for _ in range(batch_size)
            ]
        elif pattern == 'single':
            # 只缺失一个模态
            selected_patterns = [
                np.random.choice([1, 2, 3])
                for _ in range(batch_size)
            ]
        elif pattern == 'double':
            # 缺失两个模态
            selected_patterns = [
                np.random.choice([4, 5, 6])
                for _ in range(batch_size)
            ]
        elif pattern == 'all':
            # 所有模态都存在
            selected_patterns = [0] * batch_size
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        # 生成掩码
        masks = {
            'video': torch.ones(batch_size, dtype=torch.bool),
            'sensor': torch.ones(batch_size, dtype=torch.bool),
            'env': torch.ones(batch_size, dtype=torch.bool)
        }

        for i, pattern_idx in enumerate(selected_patterns):
            missing_modalities = self.missing_patterns[pattern_idx]
            for modality in missing_modalities:
                masks[modality][i] = False

        return masks


if __name__ == "__main__":
    # 测试缺失模态处理
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("="*60)
    print("Testing Missing Modality Robustness Module")
    print("="*60)

    batch_size = 4
    d_model = 256

    # 测试1: 模态Dropout
    print("\n1. Modality Dropout Test:")
    dropout = ModalityDropout(dropout_prob=0.5)

    features = {
        'video': torch.randn(batch_size, 16, d_model),
        'sensor': torch.randn(batch_size, 16, d_model),
        'env': torch.randn(batch_size, d_model)
    }

    dropped = dropout(features, training=True)
    print(f"   Original modalities: {list(features.keys())}")
    print(f"   After dropout: {[k for k, v in dropped.items() if v is not None]}")

    # 测试2: 模态插补
    print("\n2. Modality Imputation Test:")
    imputation = ModalityImputation(d_model=d_model).to(device)

    partial_features = {
        'video': torch.randn(batch_size, 16, d_model).to(device),
        'sensor': None,
        'env': torch.randn(batch_size, d_model).to(device)
    }

    imputed = imputation(partial_features, missing_modalities=['sensor'])
    print(f"   Missing: sensor")
    print(f"   After imputation: {[k for k, v in imputed.items() if v is not None]}")
    print(f"   Imputed sensor shape: {imputed['sensor'].shape}")

    # 测试3: 鲁棒融合
    print("\n3. Robust Fusion Test:")
    robust_fusion = RobustMultimodalFusion(
        d_model=d_model,
        num_modalities=3,
        dropout_prob=0.3
    ).to(device)

    # 场景1: 所有模态都存在
    full_features = {
        'video': torch.randn(batch_size, 16, d_model).to(device),
        'sensor': torch.randn(batch_size, 16, d_model).to(device),
        'env': torch.randn(batch_size, d_model).to(device)
    }

    output1 = robust_fusion(full_features, training=False)
    print(f"   Scenario 1 (all modalities):")
    print(f"     Fused features: {output1['fused_features'].shape}")
    print(f"     Confidences: {list(output1['confidences'].keys())}")

    # 场景2: 缺失视频模态
    partial_features = {
        'video': None,
        'sensor': torch.randn(batch_size, 16, d_model).to(device),
        'env': torch.randn(batch_size, d_model).to(device)
    }

    output2 = robust_fusion(partial_features, training=False)
    print(f"   Scenario 2 (missing video):")
    print(f"     Fused features: {output2['fused_features'].shape}")
    print(f"     Imputed modalities: {output2['imputed_modalities']}")

    # 测试4: 掩码生成器
    print("\n4. Mask Generator Test:")
    mask_gen = ModalityMaskGenerator(num_modalities=3)

    masks = mask_gen.generate_mask(batch_size, pattern='random')
    print(f"   Generated masks:")
    for modality, mask in masks.items():
        print(f"     {modality}: {mask.sum().item()}/{batch_size} available")

    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)
