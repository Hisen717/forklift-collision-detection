"""
对比学习框架实现
支持SimCLR和MoCo v3，包含多模态和时序对比学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import numpy as np


class ProjectionHead(nn.Module):
    """投影头，用于对比学习"""

    def __init__(self, input_dim: int, hidden_dim: int = 2048, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiModalEncoder(nn.Module):
    """多模态编码器"""

    def __init__(
        self,
        video_dim: int = 2048,
        imu_dim: int = 128,
        audio_dim: int = 512,
        hidden_dim: int = 1024,
        output_dim: int = 512
    ):
        super().__init__()

        # 各模态编码器
        self.video_encoder = nn.Sequential(
            nn.Linear(video_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.imu_encoder = nn.Sequential(
            nn.Linear(imu_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(
        self,
        video: torch.Tensor,
        imu: torch.Tensor,
        audio: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            video: (B, video_dim)
            imu: (B, imu_dim)
            audio: (B, audio_dim)
            modality_mask: (B, 3) 模态可用性掩码
        """
        v_feat = self.video_encoder(video)
        i_feat = self.imu_encoder(imu)
        a_feat = self.audio_encoder(audio)

        # 应用模态dropout
        if modality_mask is not None:
            v_feat = v_feat * modality_mask[:, 0:1]
            i_feat = i_feat * modality_mask[:, 1:2]
            a_feat = a_feat * modality_mask[:, 2:3]

        # 融合
        combined = torch.cat([v_feat, i_feat, a_feat], dim=1)
        return self.fusion(combined)


class TemporalEncoder(nn.Module):
    """时序编码器，用于时序对比学习"""

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.projection = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, D) 时序特征
        Returns:
            sequence_feat: (B, T, hidden_dim) 序列特征
            global_feat: (B, hidden_dim) 全局特征
        """
        lstm_out, (h_n, _) = self.lstm(x)
        sequence_feat = self.projection(lstm_out)

        # 全局特征：最后一层的前向和后向隐状态拼接
        global_feat = torch.cat([h_n[-2], h_n[-1]], dim=1)
        global_feat = self.projection(global_feat)

        return sequence_feat, global_feat


class SimCLRFramework(nn.Module):
    """
    SimCLR对比学习框架
    支持多模态和时序对比学习
    """

    def __init__(
        self,
        encoder: nn.Module,
        projection_dim: int = 128,
        temperature: float = 0.07,
        use_temporal: bool = True
    ):
        super().__init__()
        self.encoder = encoder
        self.temperature = temperature
        self.use_temporal = use_temporal

        # 获取编码器输出维度
        encoder_dim = self._get_encoder_dim()

        # 投影头
        self.projection_head = ProjectionHead(encoder_dim, output_dim=projection_dim)

        # 时序编码器（可选）
        if use_temporal:
            self.temporal_encoder = TemporalEncoder(encoder_dim)
            self.temporal_projection = ProjectionHead(512, output_dim=projection_dim)

    def _get_encoder_dim(self) -> int:
        """获取编码器输出维度"""
        if hasattr(self.encoder, 'output_dim'):
            return self.encoder.output_dim
        return 512  # 默认值

    def forward(
        self,
        x1: Dict[str, torch.Tensor],
        x2: Dict[str, torch.Tensor],
        temporal_x1: Optional[torch.Tensor] = None,
        temporal_x2: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x1, x2: 两个增强视图的多模态输入
            temporal_x1, temporal_x2: 时序特征 (B, T, D)
        """
        # 编码
        h1 = self.encoder(**x1)
        h2 = self.encoder(**x2)

        # 投影
        z1 = self.projection_head(h1)
        z2 = self.projection_head(h2)

        # 归一化
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # 计算对比损失
        loss = self.nt_xent_loss(z1, z2)

        outputs = {
            'loss': loss,
            'z1': z1,
            'z2': z2,
            'h1': h1,
            'h2': h2
        }

        # 时序对比学习
        if self.use_temporal and temporal_x1 is not None:
            _, t1_global = self.temporal_encoder(temporal_x1)
            _, t2_global = self.temporal_encoder(temporal_x2)

            tz1 = self.temporal_projection(t1_global)
            tz2 = self.temporal_projection(t2_global)

            tz1 = F.normalize(tz1, dim=1)
            tz2 = F.normalize(tz2, dim=1)

            temporal_loss = self.nt_xent_loss(tz1, tz2)
            outputs['temporal_loss'] = temporal_loss
            outputs['total_loss'] = loss + 0.5 * temporal_loss
        else:
            outputs['total_loss'] = loss

        return outputs

    def nt_xent_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """NT-Xent (Normalized Temperature-scaled Cross Entropy) 损失"""
        batch_size = z1.size(0)

        # 拼接两个视图
        z = torch.cat([z1, z2], dim=0)  # (2B, D)

        # 计算相似度矩阵
        sim_matrix = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)

        # 创建标签：对角线上的正样本对
        labels = torch.arange(batch_size, device=z.device)
        labels = torch.cat([labels + batch_size, labels])

        # 移除自身相似度
        mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        sim_matrix = sim_matrix.masked_fill(mask, -9e15)

        # 计算损失
        loss = F.cross_entropy(sim_matrix, labels)

        return loss


class MoCoV3Framework(nn.Module):
    """
    MoCo v3对比学习框架
    使用动量编码器和队列机制
    """

    def __init__(
        self,
        encoder: nn.Module,
        projection_dim: int = 128,
        temperature: float = 0.2,
        momentum: float = 0.999,
        queue_size: int = 65536
    ):
        super().__init__()

        self.temperature = temperature
        self.momentum = momentum
        self.queue_size = queue_size

        # 查询编码器
        self.encoder_q = encoder
        encoder_dim = self._get_encoder_dim()
        self.projection_q = ProjectionHead(encoder_dim, output_dim=projection_dim)

        # 键编码器（动量更新）
        self.encoder_k = self._create_momentum_encoder(encoder)
        self.projection_k = ProjectionHead(encoder_dim, output_dim=projection_dim)

        # 初始化键编码器参数
        self._initialize_momentum_encoder()

        # 注册队列
        self.register_buffer("queue", torch.randn(projection_dim, queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    def _get_encoder_dim(self) -> int:
        if hasattr(self.encoder_q, 'output_dim'):
            return self.encoder_q.output_dim
        return 512

    def _create_momentum_encoder(self, encoder: nn.Module) -> nn.Module:
        """创建动量编码器"""
        import copy
        momentum_encoder = copy.deepcopy(encoder)
        for param in momentum_encoder.parameters():
            param.requires_grad = False
        return momentum_encoder

    def _initialize_momentum_encoder(self):
        """初始化动量编码器参数"""
        for param_q, param_k in zip(
            self.encoder_q.parameters(),
            self.encoder_k.parameters()
        ):
            param_k.data.copy_(param_q.data)

        for param_q, param_k in zip(
            self.projection_q.parameters(),
            self.projection_k.parameters()
        ):
            param_k.data.copy_(param_q.data)

    @torch.no_grad()
    def _momentum_update(self):
        """动量更新键编码器"""
        for param_q, param_k in zip(
            self.encoder_q.parameters(),
            self.encoder_k.parameters()
        ):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

        for param_q, param_k in zip(
            self.projection_q.parameters(),
            self.projection_k.parameters()
        ):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        """更新队列"""
        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)

        # 替换队列中的键
        if ptr + batch_size <= self.queue_size:
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            # 循环队列
            remaining = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, :batch_size - remaining] = keys[remaining:].T

        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr

    def forward(
        self,
        x_q: Dict[str, torch.Tensor],
        x_k: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x_q: 查询样本
            x_k: 键样本
        """
        # 查询编码
        h_q = self.encoder_q(**x_q)
        q = self.projection_q(h_q)
        q = F.normalize(q, dim=1)

        # 键编码（无梯度）
        with torch.no_grad():
            self._momentum_update()

            h_k = self.encoder_k(**x_k)
            k = self.projection_k(h_k)
            k = F.normalize(k, dim=1)

        # 计算logits
        # 正样本：q和k
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)

        # 负样本：q和队列
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])

        # logits: (B, 1+K)
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature

        # 标签：正样本在第0位
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

        # 计算损失
        loss = F.cross_entropy(logits, labels)

        # 更新队列
        self._dequeue_and_enqueue(k)

        return {
            'loss': loss,
            'q': q,
            'k': k,
            'h_q': h_q,
            'logits': logits
        }


class CrossModalContrastiveLoss(nn.Module):
    """跨模态对比损失"""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        video_feat: torch.Tensor,
        imu_feat: torch.Tensor,
        audio_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        计算跨模态对比损失
        同一样本的不同模态为正样本对
        """
        # 归一化
        video_feat = F.normalize(video_feat, dim=1)
        imu_feat = F.normalize(imu_feat, dim=1)
        audio_feat = F.normalize(audio_feat, dim=1)

        # 计算跨模态相似度
        video_imu_sim = torch.mm(video_feat, imu_feat.t()) / self.temperature
        video_audio_sim = torch.mm(video_feat, audio_feat.t()) / self.temperature
        imu_audio_sim = torch.mm(imu_feat, audio_feat.t()) / self.temperature

        batch_size = video_feat.size(0)
        labels = torch.arange(batch_size, device=video_feat.device)

        # 三个跨模态损失
        loss1 = F.cross_entropy(video_imu_sim, labels)
        loss2 = F.cross_entropy(video_audio_sim, labels)
        loss3 = F.cross_entropy(imu_audio_sim, labels)

        return (loss1 + loss2 + loss3) / 3.0


if __name__ == "__main__":
    # 测试代码
    print("Testing Contrastive Learning Framework...")

    # 创建多模态编码器
    encoder = MultiModalEncoder()

    # 测试SimCLR
    simclr = SimCLRFramework(encoder, use_temporal=True)

    # 模拟输入
    batch_size = 8
    x1 = {
        'video': torch.randn(batch_size, 2048),
        'imu': torch.randn(batch_size, 128),
        'audio': torch.randn(batch_size, 512)
    }
    x2 = {
        'video': torch.randn(batch_size, 2048),
        'imu': torch.randn(batch_size, 128),
        'audio': torch.randn(batch_size, 512)
    }
    temporal_x1 = torch.randn(batch_size, 10, 512)
    temporal_x2 = torch.randn(batch_size, 10, 512)

    outputs = simclr(x1, x2, temporal_x1, temporal_x2)
    print(f"SimCLR Loss: {outputs['total_loss'].item():.4f}")

    # 测试MoCo v3
    encoder2 = MultiModalEncoder()
    moco = MoCoV3Framework(encoder2)
    outputs = moco(x1, x2)
    print(f"MoCo v3 Loss: {outputs['loss'].item():.4f}")

    print("All tests passed!")
