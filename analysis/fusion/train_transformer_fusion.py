"""
Transformer Multimodal Fusion 训练脚本
完整对比实验：Ours (Cross-Modal Attention + Dynamic Weight) vs SimpleFusion, MMFormer, MBT

使用模拟多模态数据进行训练和评估，支持多随机种子重复实验和统计检验。
"""

import os
import sys
import json
import time
import random
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from scipy import stats

warnings.filterwarnings("ignore")

# ============================================================
# 路径设置
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results" / "full_comparison"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 将项目根目录加入 sys.path 以便导入
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.fusion.baseline_methods import SimpleFusion, MMFormer, MBT, BaselineOutput
from analysis.fusion.transformer_fusion import (
    CrossModalAttention, ModalityFusionBlock, DynamicWeightLearner
)


# ============================================================
# OursMethod: 简化版 TransformerMultimodalFusion
# 直接接受已提取的特征张量，与基线方法接口一致
# ============================================================
class OursMethod(nn.Module):
    """
    Ours: Cross-Modal Attention + Dynamic Weight Learning

    与 TransformerMultimodalFusion 共享核心模块（跨模态注意力 + 动态权重），
    但跳过原始数据编码器，直接接受已提取的特征张量。
    接口与 SimpleFusion / MMFormer / MBT 一致。
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        num_fusion_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        num_risk_classes: int = 5,
    ):
        super().__init__()
        self.d_model = d_model

        # 跨模态融合层（与 TransformerMultimodalFusion 相同）
        self.fusion_layers = nn.ModuleList([
            ModalityFusionBlock(d_model, num_heads, dim_feedforward, dropout)
            for _ in range(num_fusion_layers)
        ])

        # 动态权重学习（与 TransformerMultimodalFusion 相同）
        self.weight_learner = DynamicWeightLearner(d_model, num_modalities=3)

        # 环境特征投影（env 没有时序维度，需要 unsqueeze）
        # 无需额外投影，假设输入已经是 d_model 维

        # 输出头
        self.collision_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_risk_classes),
        )

    def forward(
        self,
        video_features=None,   # [B, T, D]
        sensor_features=None,  # [B, T, D]
        env_features=None,     # [B, D]
    ) -> BaselineOutput:
        batch_size = (
            video_features.size(0) if video_features is not None
            else sensor_features.size(0) if sensor_features is not None
            else env_features.size(0)
        )
        device = next(self.parameters()).device

        video_feat = video_features   # 已经是 [B, T, D]
        sensor_feat = sensor_features  # 已经是 [B, T, D]
        env_feat = env_features.unsqueeze(1) if env_features is not None else None  # [B,1,D]

        # 跨模态融合
        if video_feat is not None and sensor_feat is not None:
            for fusion_layer in self.fusion_layers:
                video_feat, _ = fusion_layer(video_feat, sensor_feat, None, None)
                sensor_feat, _ = fusion_layer(sensor_feat, video_feat, None, None)

        # 环境信息融合
        if env_feat is not None:
            if video_feat is not None:
                video_feat, _ = self.fusion_layers[0](video_feat, env_feat, None, None)
            if sensor_feat is not None:
                sensor_feat, _ = self.fusion_layers[0](sensor_feat, env_feat, None, None)

        # 动态权重
        modality_features = [video_feat, sensor_feat, env_feat]
        modality_masks = [None, None, None]
        fusion_weights = self.weight_learner(modality_features, modality_masks)

        # 加权融合
        fused = torch.zeros(batch_size, self.d_model, device=device)
        if video_feat is not None:
            fused += fusion_weights[:, 0:1] * video_feat.mean(dim=1)
        if sensor_feat is not None:
            fused += fusion_weights[:, 1:2] * sensor_feat.mean(dim=1)
        if env_feat is not None:
            fused += fusion_weights[:, 2:3] * env_feat.squeeze(1)

        collision_prob = self.collision_head(fused)
        risk_level = self.risk_head(fused)

        return BaselineOutput(
            collision_prob=collision_prob,
            risk_level=risk_level,
            fused_features=fused,
        )


# ============================================================
# 模拟多模态数据集
# ============================================================
class MultimodalCollisionDataset(Dataset):
    """
    模拟多模态碰撞检测数据集
    - video_features: [T, 256]  视频特征序列
    - sensor_features: [T, 256] 传感器特征序列
    - env_features: [256]       环境特征
    - label: 0 或 1             碰撞标签
    """

    def __init__(self, num_samples: int = 5000, seq_len: int = 16, feat_dim: int = 256,
                 positive_ratio: float = 0.3, seed: int = 42):
        super().__init__()
        rng = np.random.RandomState(seed)

        self.video_features = []
        self.sensor_features = []
        self.env_features = []
        self.labels = []

        for i in range(num_samples):
            is_collision = 1 if rng.rand() < positive_ratio else 0

            # 生成带有类别区分度的特征
            # 碰撞样本：特征均值偏移 + 时序末端出现异常模式
            base_shift = 0.5 * is_collision

            # 视频特征
            vf = rng.randn(seq_len, feat_dim).astype(np.float32) * 0.5
            if is_collision:
                # 碰撞场景：后半段出现突变
                vf[seq_len // 2:] += rng.randn(seq_len - seq_len // 2, feat_dim).astype(np.float32) * 0.3 + base_shift
            self.video_features.append(vf)

            # 传感器特征
            sf = rng.randn(seq_len, feat_dim).astype(np.float32) * 0.5
            if is_collision:
                sf[seq_len // 2:] += rng.randn(seq_len - seq_len // 2, feat_dim).astype(np.float32) * 0.4 + base_shift * 0.8
            self.sensor_features.append(sf)

            # 环境特征
            ef = rng.randn(feat_dim).astype(np.float32) * 0.3
            if is_collision:
                ef += base_shift * 0.5
            self.env_features.append(ef)

            self.labels.append(is_collision)

        self.labels = np.array(self.labels, dtype=np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.video_features[idx]),
            torch.from_numpy(self.sensor_features[idx]),
            torch.from_numpy(self.env_features[idx]),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


# ============================================================
# 训练 / 评估工具函数
# ============================================================
def set_seed(seed: int):
    """设置全局随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for video, sensor, env, label in dataloader:
        video, sensor, env, label = (
            video.to(device), sensor.to(device), env.to(device), label.to(device),
        )
        optimizer.zero_grad()
        output = model(video, sensor, env)
        loss = criterion(output.collision_prob.squeeze(-1), label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * label.size(0)
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0.0
    for video, sensor, env, label in dataloader:
        video, sensor, env, label = (
            video.to(device), sensor.to(device), env.to(device), label.to(device),
        )
        output = model(video, sensor, env)
        loss = criterion(output.collision_prob.squeeze(-1), label)
        total_loss += loss.item() * label.size(0)
        all_probs.append(output.collision_prob.squeeze(-1).cpu().numpy())
        all_labels.append(label.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = (all_probs >= 0.5).astype(int)

    metrics = {
        "loss": total_loss / len(dataloader.dataset),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "auc": roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0,
    }
    return metrics


# ============================================================
# 单次实验：训练一个模型并返回测试指标
# ============================================================
def run_single_experiment(model_cls, model_kwargs, train_loader, val_loader, test_loader,
                          device, num_epochs=30, lr=1e-3, patience=5):
    """训练模型并返回最佳测试集指标"""
    model = model_cls(**model_kwargs).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.BCELoss()

    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["loss"])

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # 加载最佳模型并在测试集上评估
    model.load_state_dict(best_state)
    model.to(device)
    test_metrics = evaluate(model, test_loader, criterion, device)
    param_count = sum(p.numel() for p in model.parameters())
    test_metrics["params"] = param_count
    return test_metrics


# ============================================================
# 结果输出：Markdown 表格 + LaTeX 表格 + 配对 t 检验
# ============================================================
METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "auc"]


def format_mean_std(values):
    return f"{np.mean(values):.4f} +/- {np.std(values):.4f}"


def generate_markdown_table(all_results: dict) -> str:
    """生成 Markdown 对比表格"""
    header = "| Method | " + " | ".join([m.capitalize() for m in METRIC_NAMES]) + " | Params |"
    sep = "|" + "|".join(["---"] * (len(METRIC_NAMES) + 2)) + "|"
    rows = [header, sep]
    for method, seeds_results in all_results.items():
        cols = [method]
        for m in METRIC_NAMES:
            vals = [r[m] for r in seeds_results]
            cols.append(format_mean_std(vals))
        cols.append(f"{seeds_results[0]['params']:,}")
        rows.append("| " + " | ".join(cols) + " |")
    return "\n".join(rows)


def generate_latex_table(all_results: dict) -> str:
    """生成 LaTeX 对比表格"""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Multimodal Fusion Methods Comparison}",
        r"\label{tab:fusion_comparison}",
        r"\begin{tabular}{l" + "c" * len(METRIC_NAMES) + "c}",
        r"\toprule",
        "Method & " + " & ".join([m.capitalize() for m in METRIC_NAMES]) + r" & Params \\",
        r"\midrule",
    ]
    for method, seeds_results in all_results.items():
        cols = [method.replace("_", r"\_")]
        for m in METRIC_NAMES:
            vals = [r[m] for r in seeds_results]
            mean, std = np.mean(vals), np.std(vals)
            cols.append(f"{mean:.4f}$\\pm${std:.4f}")
        cols.append(f"{seeds_results[0]['params']:,}")
        lines.append(" & ".join(cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def run_paired_t_tests(all_results: dict) -> str:
    """对 Ours 与每个基线在各指标上做配对 t 检验"""
    ours_key = "Ours"
    lines = ["=" * 60, "Paired t-test: Ours vs Baselines", "=" * 60]
    for baseline in all_results:
        if baseline == ours_key:
            continue
        lines.append(f"\n--- {ours_key} vs {baseline} ---")
        for m in METRIC_NAMES:
            ours_vals = [r[m] for r in all_results[ours_key]]
            base_vals = [r[m] for r in all_results[baseline]]
            if len(ours_vals) < 2:
                lines.append(f"  {m}: not enough seeds for t-test")
                continue
            t_stat, p_val = stats.ttest_rel(ours_vals, base_vals)
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
            lines.append(f"  {m:>10s}: t={t_stat:+.4f}, p={p_val:.4f} {sig}")
    return "\n".join(lines)


# ============================================================
# 主函数
# ============================================================
def main():
    # ----- 超参数 -----
    NUM_SAMPLES = 5000
    SEQ_LEN = 16
    FEAT_DIM = 256
    BATCH_SIZE = 64
    NUM_EPOCHS = 30
    LR = 1e-3
    PATIENCE = 5
    SEEDS = [42, 123, 2024]
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Samples: {NUM_SAMPLES}, Seeds: {SEEDS}")
    print(f"Split: train={TRAIN_RATIO}, val={VAL_RATIO}, test={TEST_RATIO}")
    print()

    # ----- 方法定义 -----
    methods = {
        "Ours": (OursMethod, dict(d_model=FEAT_DIM, num_heads=8, num_fusion_layers=3,
                                   dim_feedforward=1024, dropout=0.1)),
        "SimpleFusion": (SimpleFusion, dict(video_dim=FEAT_DIM, sensor_dim=FEAT_DIM,
                                             env_dim=FEAT_DIM, hidden_dim=512, dropout=0.1)),
        "MMFormer": (MMFormer, dict(d_model=FEAT_DIM, num_heads=8, num_layers=3,
                                     dim_feedforward=1024, dropout=0.1)),
        "MBT": (MBT, dict(d_model=FEAT_DIM, num_heads=8, num_bottleneck_tokens=4,
                           num_layers=3, dim_feedforward=1024, dropout=0.1)),
    }

    all_results = {name: [] for name in methods}

    for seed in SEEDS:
        print(f"{'='*60}")
        print(f"Seed = {seed}")
        print(f"{'='*60}")

        # 生成数据（每个 seed 使用不同的数据随机种子）
        dataset = MultimodalCollisionDataset(
            num_samples=NUM_SAMPLES, seq_len=SEQ_LEN, feat_dim=FEAT_DIM,
            positive_ratio=0.3, seed=seed,
        )

        # 划分数据集
        n_train = int(NUM_SAMPLES * TRAIN_RATIO)
        n_val = int(NUM_SAMPLES * VAL_RATIO)
        n_test = NUM_SAMPLES - n_train - n_val

        set_seed(seed)
        train_set, val_set, test_set = random_split(dataset, [n_train, n_val, n_test])

        train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

        for method_name, (model_cls, model_kwargs) in methods.items():
            set_seed(seed)
            print(f"  Training {method_name} ...", end=" ", flush=True)
            t0 = time.time()
            metrics = run_single_experiment(
                model_cls, model_kwargs,
                train_loader, val_loader, test_loader,
                device, num_epochs=NUM_EPOCHS, lr=LR, patience=PATIENCE,
            )
            elapsed = time.time() - t0
            all_results[method_name].append(metrics)
            print(f"done ({elapsed:.1f}s)  "
                  f"Acc={metrics['accuracy']:.4f} F1={metrics['f1']:.4f} AUC={metrics['auc']:.4f}")

        print()

    # ----- 汇总输出 -----
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    md_table = generate_markdown_table(all_results)
    print("\n[Markdown Table]\n")
    print(md_table)

    latex_table = generate_latex_table(all_results)
    print("\n[LaTeX Table]\n")
    print(latex_table)

    ttest_report = run_paired_t_tests(all_results)
    print("\n" + ttest_report)

    # ----- 保存结果 -----
    # 1. JSON 原始数据
    json_path = RESULTS_DIR / "comparison_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {json_path}")

    # 2. Markdown 表格
    md_path = RESULTS_DIR / "comparison_table.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Multimodal Fusion Methods Comparison\n\n")
        f.write(md_table + "\n")
    print(f"Markdown table saved to {md_path}")

    # 3. LaTeX 表格
    tex_path = RESULTS_DIR / "comparison_table.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(latex_table + "\n")
    print(f"LaTeX table saved to {tex_path}")

    # 4. t 检验报告
    ttest_path = RESULTS_DIR / "paired_ttest_report.txt"
    with open(ttest_path, "w", encoding="utf-8") as f:
        f.write(ttest_report + "\n")
    print(f"t-test report saved to {ttest_path}")

    # 5. 汇总摘要
    summary_path = RESULTS_DIR / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Experiment Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Samples: {NUM_SAMPLES}, Seeds: {SEEDS}\n")
        f.write(f"Split: train={TRAIN_RATIO}, val={VAL_RATIO}, test={TEST_RATIO}\n")
        f.write(f"Epochs: {NUM_EPOCHS}, LR: {LR}, Batch: {BATCH_SIZE}\n\n")
        for method, seeds_results in all_results.items():
            f.write(f"--- {method} ---\n")
            for m in METRIC_NAMES:
                vals = [r[m] for r in seeds_results]
                f.write(f"  {m}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}\n")
            f.write(f"  params: {seeds_results[0]['params']:,}\n\n")
    print(f"Summary saved to {summary_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
