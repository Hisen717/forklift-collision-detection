"""
预训练视频模型集成
支持 VideoMAE, TimeSformer, X3D 等主流视频理解模型
"""

import torch
import torch.nn as nn
from typing import Optional, Literal
import logging

logger = logging.getLogger(__name__)


class VideoMAECollisionDetector(nn.Module):
    """
    基于 VideoMAE 的碰撞检测模型
    适合: 云端部署，高精度需求
    """

    def __init__(
        self,
        num_classes: int = 6,
        freeze_backbone: bool = True,
        pretrained: bool = True
    ):
        super().__init__()

        try:
            from transformers import VideoMAEModel
        except ImportError:
            raise ImportError(
                "请安装 transformers: pip install transformers"
            )

        # 加载预训练模型
        if pretrained:
            logger.info("加载 VideoMAE 预训练权重...")
            self.backbone = VideoMAEModel.from_pretrained(
                "MCG-NJU/videomae-base"
            )
        else:
            from transformers import VideoMAEConfig
            config = VideoMAEConfig()
            self.backbone = VideoMAEModel(config)

        # 冻结backbone参数
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            logger.info("Backbone 参数已冻结")

        # 碰撞分类头
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

        self.num_classes = num_classes

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            pixel_values: [batch, channels, frames, height, width]
                         期望输入: [B, 3, 16, 224, 224]

        Returns:
            logits: [batch, num_classes]
        """
        # 提取视频特征
        outputs = self.backbone(pixel_values)
        features = outputs.last_hidden_state[:, 0]  # CLS token

        # 分类
        logits = self.classifier(features)
        return logits

    def unfreeze_backbone(self, num_layers: Optional[int] = None):
        """解冻backbone的最后几层进行微调"""
        if num_layers is None:
            # 解冻所有层
            for param in self.backbone.parameters():
                param.requires_grad = True
            logger.info("Backbone 所有层已解冻")
        else:
            # 解冻最后 num_layers 层
            layers = list(self.backbone.encoder.layer)
            for layer in layers[-num_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            logger.info(f"Backbone 最后 {num_layers} 层已解冻")


class TimeSformerCollisionDetector(nn.Module):
    """
    基于 TimeSformer 的碰撞检测模型
    适合: 实时处理，平衡性能
    """

    def __init__(
        self,
        num_classes: int = 6,
        freeze_backbone: bool = True,
        pretrained: bool = True
    ):
        super().__init__()

        try:
            from transformers import TimesformerModel
        except ImportError:
            raise ImportError(
                "请安装 transformers: pip install transformers"
            )

        # 加载预训练模型
        if pretrained:
            logger.info("加载 TimeSformer 预训练权重...")
            self.backbone = TimesformerModel.from_pretrained(
                "facebook/timesformer-base-finetuned-k400"
            )
        else:
            from transformers import TimesformerConfig
            config = TimesformerConfig()
            self.backbone = TimesformerModel(config)

        # 冻结backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(0.3),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        self.num_classes = num_classes

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            pixel_values: [batch, channels, frames, height, width]
                         期望输入: [B, 3, 8, 224, 224]

        Returns:
            logits: [batch, num_classes]
        """
        outputs = self.backbone(pixel_values)
        # 平均池化所有token
        features = outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(features)
        return logits


class X3DCollisionDetector(nn.Module):
    """
    基于 X3D 的碰撞检测模型
    适合: 边缘设备，实时推理
    """

    def __init__(
        self,
        num_classes: int = 6,
        model_size: Literal['s', 'm', 'l'] = 'm',
        pretrained: bool = True
    ):
        super().__init__()

        try:
            import torchvision.models.video as video_models
        except ImportError:
            raise ImportError(
                "请安装 torchvision: pip install torchvision"
            )

        # 加载预训练模型
        if model_size == 's':
            logger.info("加载 X3D-S 预训练权重...")
            self.backbone = video_models.x3d_s(pretrained=pretrained)
        elif model_size == 'm':
            logger.info("加载 X3D-M 预训练权重...")
            self.backbone = video_models.x3d_m(pretrained=pretrained)
        elif model_size == 'l':
            logger.info("加载 X3D-L 预训练权重...")
            self.backbone = video_models.x3d_l(pretrained=pretrained)
        else:
            raise ValueError(f"不支持的模型大小: {model_size}")

        # 替换分类头
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        self.num_classes = num_classes
        self.model_size = model_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: [batch, channels, frames, height, width]
               期望输入: [B, 3, 13, 160, 160] (X3D-S/M)

        Returns:
            logits: [batch, num_classes]
        """
        return self.backbone(x)


class SlowFastCollisionDetector(nn.Module):
    """
    基于 SlowFast 的碰撞检测模型
    适合: 精细运动分析
    """

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True
    ):
        super().__init__()

        try:
            import torch
            model = torch.hub.load(
                'facebookresearch/pytorchvideo',
                'slowfast_r50',
                pretrained=pretrained
            )
            self.backbone = model
        except Exception as e:
            logger.error(f"加载 SlowFast 失败: {e}")
            raise ImportError(
                "请安装 pytorchvideo: pip install pytorchvideo"
            )

        # 替换分类头
        in_features = self.backbone.blocks[-1].proj.out_features
        self.backbone.blocks[-1].proj = nn.Linear(in_features, num_classes)

        self.num_classes = num_classes

    def forward(self, x: list) -> torch.Tensor:
        """
        前向传播

        Args:
            x: [slow_pathway, fast_pathway]
               slow: [B, 3, 4, 224, 224]
               fast: [B, 3, 32, 224, 224]

        Returns:
            logits: [batch, num_classes]
        """
        return self.backbone(x)


def create_collision_model(
    model_type: Literal['videomae', 'timesformer', 'x3d', 'slowfast'],
    num_classes: int = 6,
    pretrained: bool = True,
    **kwargs
) -> nn.Module:
    """
    工厂函数：创建碰撞检测模型

    Args:
        model_type: 模型类型
        num_classes: 分类数量
        pretrained: 是否使用预训练权重
        **kwargs: 其他参数

    Returns:
        碰撞检测模型

    Examples:
        >>> # VideoMAE
        >>> model = create_collision_model('videomae', num_classes=6)

        >>> # X3D-M
        >>> model = create_collision_model('x3d', num_classes=6, model_size='m')

        >>> # TimeSformer
        >>> model = create_collision_model('timesformer', num_classes=6)
    """
    if model_type == 'videomae':
        return VideoMAECollisionDetector(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs
        )
    elif model_type == 'timesformer':
        return TimeSformerCollisionDetector(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs
        )
    elif model_type == 'x3d':
        return X3DCollisionDetector(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs
        )
    elif model_type == 'slowfast':
        return SlowFastCollisionDetector(
            num_classes=num_classes,
            pretrained=pretrained
        )
    else:
        raise ValueError(
            f"不支持的模型类型: {model_type}. "
            f"支持: videomae, timesformer, x3d, slowfast"
        )


# 碰撞类型定义
COLLISION_CLASSES = [
    'blind_spot',           # 盲区碰撞
    'speeding',             # 超速碰撞
    'pedestrian',           # 行人碰撞
    'cargo_drop',           # 货物掉落
    'improper_operation',   # 操作不当
    'equipment_failure'     # 设备故障
]


if __name__ == '__main__':
    # 测试代码
    import logging
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("测试预训练视频模型")
    print("=" * 60)

    # 测试 VideoMAE
    print("\n1. 测试 VideoMAE")
    try:
        model = create_collision_model('videomae', num_classes=6, pretrained=False)
        x = torch.randn(1, 3, 16, 224, 224)
        output = model(x)
        print(f"   输入形状: {x.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print("   ✓ VideoMAE 测试通过")
    except Exception as e:
        print(f"   ✗ VideoMAE 测试失败: {e}")

    # 测试 TimeSformer
    print("\n2. 测试 TimeSformer")
    try:
        model = create_collision_model('timesformer', num_classes=6, pretrained=False)
        x = torch.randn(1, 3, 8, 224, 224)
        output = model(x)
        print(f"   输入形状: {x.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print("   ✓ TimeSformer 测试通过")
    except Exception as e:
        print(f"   ✗ TimeSformer 测试失败: {e}")

    # 测试 X3D
    print("\n3. 测试 X3D")
    try:
        model = create_collision_model('x3d', num_classes=6, model_size='s', pretrained=False)
        x = torch.randn(1, 3, 13, 160, 160)
        output = model(x)
        print(f"   输入形状: {x.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print("   ✓ X3D 测试通过")
    except Exception as e:
        print(f"   ✗ X3D 测试失败: {e}")

    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)
