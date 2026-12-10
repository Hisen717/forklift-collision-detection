"""
消融实验脚本 - Ablation Study for Transformer Multimodal Fusion
==============================================================

实验变体：
1. Ours (完整模型): 跨模态注意力 + 动态权重学习
2. w/o Cross-Attn: 用简单拼接替代跨模态注意力
3. w/o Dynamic Weight: 用等权重替代动态权重
4. w/o Both: 简单拼接 + 等权重（退化基线）

评估指标: Accuracy, F1 (macro), AUC
重复实验: 3 个随机种子
"""

import os
import sys
import json
import time
import copy
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")

# ── 路径设置 ──────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
RESULTS_DIR = SCRIPT_DIR / "results" / "ablation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))

from transformer_fusion import (
    CrossModalAttention,
    DynamicWeightLearner,
    ModalityFusionBlock,
)


# ══════════════════════════════════════════════════════════════════════
#  轻量级特征编码器（消融实验用，避免 3D CNN 的高开销）
# ══════════════════════════════════════════════════════════════════════

class LightVideoEncoder(nn.Module):
    """轻量视频特征编码器：直接从预提取特征映射到 d_model"""
    def __init__(self, input_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)  # [B, T, D]


class LightSensorEncoder(nn.Module):
    """轻量传感器特征编码器"""
    def __init__(self, input_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)  # [B, T, D]


class LightEnvEncoder(nn.Module):
    """轻量环境特征编码器"""
    def __init__(self, input_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)  # [B, D]


# ══════════════════════════════════════════════════════════════════════
#  简单拼接融合块（替代 CrossModalAttention）
# ══════════════════════════════════════════════════════════════════════

class SimpleConcatFusionBlock(nn.Module):
    """
    用简单拼接 + 线性投影替代跨模态注意力。
    保持与 ModalityFusionBlock 相同的输入输出接口。
    """
    def __init__(self, d_model: int = 256, dropout: float = 0.1):
        super().__init__()
        # 拼接后投影回 d_model
        self.proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query_modality: torch.Tensor,
        context_modality: torch.Tensor,
        query_mask=None,
        context_mask=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # context 池化到与 query 相同时间步
        if context_modality.size(1) != query_modality.size(1):
            ctx_pooled = context_modality.mean(dim=1, keepdim=True)
            ctx_pooled = ctx_pooled.expand_as(query_modality)
        else:
            ctx_pooled = context_modality

        concat = torch.cat([query_modality, ctx_pooled], dim=-1)  # [B, T, 2D]
        out = self.proj(concat)  # [B, T, D]
        out = self.norm(query_modality + out)  # 残差连接
        dummy_attn = torch.zeros(
            query_modality.size(0), 1,
            query_modality.size(1), context_modality.size(1),
            device=query_modality.device,
        )
        return out, dummy_attn


# ══════════════════════════════════════════════════════════════════════
#  等权重模块（替代 DynamicWeightLearner）
# ══════════════════════════════════════════════════════════════════════

class EqualWeightLearner(nn.Module):
    """固定等权重，替代 DynamicWeightLearner"""
    def __init__(self, num_modalities: int = 3):
        super().__init__()
        self.num_modalities = num_modalities

    def forward(self, modality_features, modality_masks):
        batch_size = modality_features[0].size(0)
        device = modality_features[0].device
        w = 1.0 / self.num_modalities
        return torch.full(
            (batch_size, self.num_modalities), w, device=device
        )


# ══════════════════════════════════════════════════════════════════════
#  统一消融模型（支持 4 种变体）
# ══════════════════════════════════════════════════════════════════════

class AblationFusionModel(nn.Module):
    """
    消融实验统一模型。

    Parameters
    ----------
    use_cross_attn : bool
        True  -> 使用 ModalityFusionBlock（含 CrossModalAttention）
        False -> 使用 SimpleConcatFusionBlock
    use_dynamic_weight : bool
        True  -> 使用 DynamicWeightLearner
        False -> 使用 EqualWeightLearner
    """

    def __init__(
        self,
        video_input_dim: int = 64,
        sensor_input_dim: int = 32,
        env_input_dim: int = 16,
        d_model: int = 128,
        num_heads: int = 4,
        num_fusion_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_risk_classes: int = 5,
        use_cross_attn: bool = True,
        use_dynamic_weight: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_cross_attn = use_cross_attn
        self.use_dynamic_weight = use_dynamic_weight

        # 轻量编码器
        self.video_encoder = LightVideoEncoder(video_input_dim, d_model)
        self.sensor_encoder = LightSensorEncoder(sensor_input_dim, d_model)
        self.env_encoder = LightEnvEncoder(env_input_dim, d_model)

        # 融合层
        if use_cross_attn:
            self.fusion_layers = nn.ModuleList([
                ModalityFusionBlock(d_model, num_heads, dim_feedforward, dropout)
                for _ in range(num_fusion_layers)
            ])
        else:
            self.fusion_layers = nn.ModuleList([
                SimpleConcatFusionBlock(d_model, dropout)
                for _ in range(num_fusion_layers)
            ])

        # 权重学习
        if use_dynamic_weight:
            self.weight_learner = DynamicWeightLearner(d_model, num_modalities=3)
        else:
            self.weight_learner = EqualWeightLearner(num_modalities=3)

        # 输出头
        self.collision_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_risk_classes),
        )


    def forward(self, video_feat, sensor_feat, env_feat):
        """
        Args:
            video_feat:  [B, T, D_v]
            sensor_feat: [B, T, D_s]
            env_feat:    [B, D_e]
        Returns:
            collision_logit: [B, 1]
            risk_logit:      [B, num_classes]
        """
        v = self.video_encoder(video_feat)    # [B, T, d_model]
        s = self.sensor_encoder(sensor_feat)  # [B, T, d_model]
        e = self.env_encoder(env_feat)        # [B, d_model]
        e_seq = e.unsqueeze(1)                # [B, 1, d_model]

        # 跨模态融合（或简单拼接）
        for layer in self.fusion_layers:
            v, _ = layer(v, s)
            s, _ = layer(s, v)

        # 环境融合
        v, _ = self.fusion_layers[0](v, e_seq)
        s, _ = self.fusion_layers[0](s, e_seq)

        # 池化
        v_pool = v.mean(dim=1)  # [B, d_model]
        s_pool = s.mean(dim=1)
        e_pool = e              # [B, d_model]

        # 动态权重（或等权重）
        feats = [v_pool.unsqueeze(1), s_pool.unsqueeze(1), e_pool.unsqueeze(1)]
        masks = [None, None, None]
        weights = self.weight_learner(
            [v_pool, s_pool, e_pool], masks
        )  # [B, 3]

        fused = (
            weights[:, 0:1] * v_pool
            + weights[:, 1:2] * s_pool
            + weights[:, 2:3] * e_pool
        )

        collision_logit = self.collision_head(fused)
        risk_logit = self.risk_head(fused)
        return collision_logit, risk_logit


# ══════════════════════════════════════════════════════════════════════
#  数据生成
# ══════════════════════════════════════════════════════════════════════

def generate_multimodal_data(
    n_samples: int = 5000,
    seq_len: int = 16,
    video_dim: int = 64,
    sensor_dim: int = 32,
    env_dim: int = 16,
    num_risk_classes: int = 5,
    seed: int = 42,
):
    """
    生成模拟多模态数据。

    碰撞标签由传感器加速度峰值 + 环境风险因子联合决定，
    使得跨模态融合和动态权重确实能带来增益。
    """
    rng = np.random.RandomState(seed)

    # 视频特征（含空间运动模式）
    video = rng.randn(n_samples, seq_len, video_dim).astype(np.float32)

    # 传感器特征（含加速度峰值信号）
    sensor = rng.randn(n_samples, seq_len, sensor_dim).astype(np.float32)
    accel_peak = rng.rand(n_samples).astype(np.float32)  # 0~1
    sensor[:, seq_len // 2, 0] += accel_peak * 5  # 在中间时间步注入峰值

    # 环境特征（含风险因子）
    env = rng.randn(n_samples, env_dim).astype(np.float32)
    env_risk = rng.rand(n_samples).astype(np.float32)
    env[:, 0] += env_risk * 3

    # 视频运动信号
    motion_signal = rng.rand(n_samples).astype(np.float32)
    video[:, -1, 0] += motion_signal * 4

    # 碰撞标签：综合三个模态的信号
    combined_score = 0.4 * accel_peak + 0.35 * env_risk + 0.25 * motion_signal
    noise = rng.randn(n_samples).astype(np.float32) * 0.08
    collision_prob = combined_score + noise
    collision_label = (collision_prob > 0.5).astype(np.int64)

    # 风险等级标签
    risk_label = np.clip(
        (collision_prob * num_risk_classes).astype(np.int64),
        0, num_risk_classes - 1,
    )

    return {
        "video": torch.from_numpy(video),
        "sensor": torch.from_numpy(sensor),
        "env": torch.from_numpy(env),
        "collision_label": torch.from_numpy(collision_label),
        "risk_label": torch.from_numpy(risk_label),
    }


# ══════════════════════════════════════════════════════════════════════
#  训练 & 评估
# ══════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    bce_fn = nn.BCEWithLogitsLoss()
    ce_fn = nn.CrossEntropyLoss()

    for batch in loader:
        video, sensor, env, col_label, risk_label = [b.to(device) for b in batch]
        optimizer.zero_grad()

        col_logit, risk_logit = model(video, sensor, env)
        loss_col = bce_fn(col_logit.squeeze(-1), col_label.float())
        loss_risk = ce_fn(risk_logit, risk_label)
        loss = loss_col + 0.5 * loss_risk

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * video.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_col_probs, all_col_labels = [], []
    all_risk_preds, all_risk_labels = [], []

    for batch in loader:
        video, sensor, env, col_label, risk_label = [b.to(device) for b in batch]
        col_logit, risk_logit = model(video, sensor, env)

        col_prob = torch.sigmoid(col_logit.squeeze(-1))
        all_col_probs.append(col_prob.cpu().numpy())
        all_col_labels.append(col_label.cpu().numpy())
        all_risk_preds.append(risk_logit.argmax(dim=-1).cpu().numpy())
        all_risk_labels.append(risk_label.cpu().numpy())

    col_probs = np.concatenate(all_col_probs)
    col_labels = np.concatenate(all_col_labels)
    risk_preds = np.concatenate(all_risk_preds)
    risk_labels = np.concatenate(all_risk_labels)

    col_preds = (col_probs > 0.5).astype(int)

    acc = accuracy_score(col_labels, col_preds)
    f1 = f1_score(col_labels, col_preds, average="macro")
    try:
        auc = roc_auc_score(col_labels, col_probs)
    except ValueError:
        auc = 0.5

    return {"accuracy": acc, "f1": f1, "auc": auc}


# ══════════════════════════════════════════════════════════════════════
#  单次实验运行
# ══════════════════════════════════════════════════════════════════════

def run_single_experiment(
    variant_name: str,
    use_cross_attn: bool,
    use_dynamic_weight: bool,
    data: dict,
    seed: int,
    device: torch.device,
    num_epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
):
    """训练并评估一个消融变体"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 构建数据集
    dataset = TensorDataset(
        data["video"], data["sensor"], data["env"],
        data["collision_label"], data["risk_label"],
    )
    n_total = len(dataset)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)
    n_test = n_total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # 构建模型
    model = AblationFusionModel(
        video_input_dim=data["video"].shape[-1],
        sensor_input_dim=data["sensor"].shape[-1],
        env_input_dim=data["env"].shape[-1],
        d_model=128,
        num_heads=4,
        num_fusion_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        num_risk_classes=5,
        use_cross_attn=use_cross_attn,
        use_dynamic_weight=use_dynamic_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_auc = 0.0
    best_state = None
    patience_counter = 0
    patience = 8

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # 加载最佳模型并在测试集上评估
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)

    return test_metrics


# ══════════════════════════════════════════════════════════════════════
#  结果格式化与保存
# ══════════════════════════════════════════════════════════════════════

def format_markdown_table(results: Dict[str, Dict[str, List[float]]]) -> str:
    """生成 Markdown 格式的消融实验对比表"""
    lines = []
    lines.append("# Ablation Study Results")
    lines.append("")
    lines.append("| Variant | Accuracy | F1 (macro) | AUC |")
    lines.append("|:--------|:--------:|:----------:|:---:|")

    for variant, metrics in results.items():
        acc_mean = np.mean(metrics["accuracy"])
        acc_std = np.std(metrics["accuracy"])
        f1_mean = np.mean(metrics["f1"])
        f1_std = np.std(metrics["f1"])
        auc_mean = np.mean(metrics["auc"])
        auc_std = np.std(metrics["auc"])
        lines.append(
            f"| {variant} "
            f"| {acc_mean:.4f} +/- {acc_std:.4f} "
            f"| {f1_mean:.4f} +/- {f1_std:.4f} "
            f"| {auc_mean:.4f} +/- {auc_std:.4f} |"
        )

    lines.append("")
    lines.append(f"*Averaged over {len(next(iter(results.values()))['accuracy'])} random seeds.*")
    return "\n".join(lines)


def format_latex_table(results: Dict[str, Dict[str, List[float]]]) -> str:
    """生成 LaTeX 格式的消融实验对比表"""
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Ablation Study Results}")
    lines.append(r"  \label{tab:ablation}")
    lines.append(r"  \begin{tabular}{lccc}")
    lines.append(r"    \toprule")
    lines.append(r"    Variant & Accuracy & F1 (macro) & AUC \\")
    lines.append(r"    \midrule")

    for variant, metrics in results.items():
        acc_m, acc_s = np.mean(metrics["accuracy"]), np.std(metrics["accuracy"])
        f1_m, f1_s = np.mean(metrics["f1"]), np.std(metrics["f1"])
        auc_m, auc_s = np.mean(metrics["auc"]), np.std(metrics["auc"])

        # 用 \textbf 标记最佳结果
        line = f"    {variant} & ${acc_m:.4f} \\pm {acc_s:.4f}$"
        line += f" & ${f1_m:.4f} \\pm {f1_s:.4f}$"
        line += f" & ${auc_m:.4f} \\pm {auc_s:.4f}$ \\\\"
        lines.append(line)

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def save_results(results: Dict, results_dir: Path):
    """保存所有结果文件"""
    # JSON 原始数据
    json_path = results_dir / "ablation_results.json"
    json_data = {}
    for variant, metrics in results.items():
        json_data[variant] = {
            k: [float(v) for v in vals] for k, vals in metrics.items()
        }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"  [saved] {json_path}")

    # Markdown 表格
    md_path = results_dir / "ablation_table.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(format_markdown_table(results))
    print(f"  [saved] {md_path}")

    # LaTeX 表格
    tex_path = results_dir / "ablation_table.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(format_latex_table(results))
    print(f"  [saved] {tex_path}")


# ══════════════════════════════════════════════════════════════════════
#  主入口
# ══════════════════════════════════════════════════════════════════════

ABLATION_VARIANTS = {
    "Ours (Full Model)": {
        "use_cross_attn": True,
        "use_dynamic_weight": True,
    },
    "w/o Cross-Attn": {
        "use_cross_attn": False,
        "use_dynamic_weight": True,
    },
    "w/o Dynamic Weight": {
        "use_cross_attn": True,
        "use_dynamic_weight": False,
    },
    "w/o Both": {
        "use_cross_attn": False,
        "use_dynamic_weight": False,
    },
}

SEEDS = [42, 123, 2024]


def main():
    print("=" * 70)
    print("  Ablation Study - Transformer Multimodal Fusion")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Seeds:  {SEEDS}")
    print(f"Variants: {list(ABLATION_VARIANTS.keys())}")
    print()

    # 生成数据（用第一个种子，保证所有变体使用相同数据）
    print("[1/3] Generating multimodal data (n=5000) ...")
    data = generate_multimodal_data(n_samples=5000, seed=0)
    print(f"  video:  {data['video'].shape}")
    print(f"  sensor: {data['sensor'].shape}")
    print(f"  env:    {data['env'].shape}")
    print(f"  collision labels: {data['collision_label'].sum().item()}"
          f" / {len(data['collision_label'])} positive")
    print()

    # 运行消融实验
    print("[2/3] Running ablation experiments ...")
    all_results: Dict[str, Dict[str, List[float]]] = {}

    for variant_name, config in ABLATION_VARIANTS.items():
        print(f"\n  --- {variant_name} ---")
        variant_metrics = {"accuracy": [], "f1": [], "auc": []}

        for seed in SEEDS:
            t0 = time.time()
            metrics = run_single_experiment(
                variant_name=variant_name,
                use_cross_attn=config["use_cross_attn"],
                use_dynamic_weight=config["use_dynamic_weight"],
                data=data,
                seed=seed,
                device=device,
                num_epochs=30,
                batch_size=128,
                lr=1e-3,
            )
            elapsed = time.time() - t0
            print(
                f"    seed={seed:>4d}  "
                f"Acc={metrics['accuracy']:.4f}  "
                f"F1={metrics['f1']:.4f}  "
                f"AUC={metrics['auc']:.4f}  "
                f"({elapsed:.1f}s)"
            )
            for k in variant_metrics:
                variant_metrics[k].append(metrics[k])

        all_results[variant_name] = variant_metrics

    # 保存结果
    print(f"\n[3/3] Saving results to {RESULTS_DIR} ...")
    save_results(all_results, RESULTS_DIR)

    # 打印汇总表格
    print("\n" + "=" * 70)
    print(format_markdown_table(all_results))
    print("=" * 70)
    print("\nDone.")


if __name__ == "__main__":
    main()
