#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
大规模训练脚本 - 叉车碰撞检测
使用增强数据集训练 CNN、LSTM、GRU 三种分类器，
5 个随机种子重复实验，记录完整指标并生成对比表格和训练曲线。
"""

import os
import sys
import json
import time
import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 路径设置 ──────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import SensorCNN1D, SensorLSTM, SensorGRU, FocalLoss

DATA_AUG_DIR = os.path.join(SCRIPT_DIR, 'processed_data', 'augmented')
DATA_DIR = os.path.join(SCRIPT_DIR, 'processed_data')
RESULT_DIR = os.path.join(SCRIPT_DIR, 'results', 'large_scale')

# ── 超参数 ────────────────────────────────────────────────────────────
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3          # L2 正则化
DROPOUT_RATE = 0.5
EARLY_STOP_PATIENCE = 15
SEEDS = [42, 123, 456, 789, 1024]
FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0

# ── 工具函数 ──────────────────────────────────────────────────────────

def set_seed(seed: int):
    """固定所有随机种子以保证可复现性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def load_data():
    """加载增强训练集、验证集、测试集"""
    X_train = np.load(os.path.join(DATA_AUG_DIR, 'X_train_augmented.npy'))
    y_train = np.load(os.path.join(DATA_AUG_DIR, 'y_train_augmented.npy'))
    X_val = np.load(os.path.join(DATA_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(DATA_DIR, 'y_val.npy'))
    X_test = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(DATA_DIR, 'y_test.npy'))

    print(f"训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"验证集: X={X_val.shape}, y={y_val.shape}")
    print(f"测试集: X={X_test.shape}, y={y_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def compute_class_weights(y):
    """根据标签分布计算类别权重"""
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    weights = {}
    for c, cnt in zip(classes, counts):
        weights[int(c)] = total / (len(classes) * cnt)
    print(f"类别分布: {dict(zip(classes.tolist(), counts.tolist()))}")
    print(f"类别权重: {weights}")
    return weights


def make_loaders(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=BATCH_SIZE):
    """构建 DataLoader"""
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )
    test_ds = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


# ── 模型构建 ──────────────────────────────────────────────────────────

def build_model(model_name: str, dropout_rate=DROPOUT_RATE):
    """根据名称构建模型"""
    if model_name == 'CNN':
        return SensorCNN1D(input_channels=6, dropout_rate=dropout_rate)
    elif model_name == 'LSTM':
        return SensorLSTM(input_size=6, hidden_size=64, num_layers=2, dropout_rate=dropout_rate)
    elif model_name == 'GRU':
        return SensorGRU(input_size=6, hidden_size=64, num_layers=2, dropout_rate=dropout_rate)
    else:
        raise ValueError(f"未知模型: {model_name}")


# ── 训练单次实验 ──────────────────────────────────────────────────────

def train_single_run(model_name, seed, train_loader, val_loader, test_loader,
                     class_weights, device, save_dir):
    """
    训练一次实验（指定模型 + 种子），返回测试指标和训练历史。
    """
    set_seed(seed)
    run_dir = os.path.join(save_dir, f"{model_name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    model = build_model(model_name).to(device)

    # 优化器 — 使用 L2 正则化 (weight_decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    criterion = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)

    # 类别权重张量（用于加权采样 / 可选）
    if class_weights:
        max_cls = max(int(k) for k in class_weights)
        cw_tensor = torch.tensor(
            [class_weights.get(i, 1.0) for i in range(max_cls + 1)],
            dtype=torch.float32
        ).to(device)
    else:
        cw_tensor = None

    history = defaultdict(list)
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        # ---- 训练 ----
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            # 如果有类别权重，额外加权
            if cw_tensor is not None:
                sample_w = cw_tensor[y_batch.long()]
                loss = (loss * sample_w.mean())  # 简单缩放
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
            train_correct += ((preds > 0.5).float() == y_batch).sum().item()
            train_total += X_batch.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # ---- 验证 ----
        model.eval()
        val_loss_sum, val_total = 0.0, 0
        val_probs, val_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                val_loss_sum += loss.item() * X_batch.size(0)
                val_total += X_batch.size(0)
                val_probs.extend(preds.cpu().numpy().tolist())
                val_labels.extend(y_batch.cpu().numpy().tolist())

        val_loss = val_loss_sum / val_total
        val_preds_bin = [1 if p > 0.5 else 0 for p in val_probs]
        val_acc = accuracy_score(val_labels, val_preds_bin)
        val_f1 = f1_score(val_labels, val_preds_bin, zero_division=0)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        scheduler.step(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  [{model_name} seed={seed}] Epoch {epoch:3d}/{EPOCHS}  "
                  f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}")

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"  [{model_name} seed={seed}] 早停于 epoch {epoch}")
            break

    # 恢复最佳权重
    if best_state is not None:
        model.load_state_dict(best_state)

    # 保存最佳模型
    torch.save({
        'model_state_dict': best_state or model.state_dict(),
        'model_class': model_name,
        'seed': seed,
    }, os.path.join(run_dir, 'best_model.pth'))

    # ---- 在验证集上找最优阈值 ----
    model.eval()
    val_probs_final, val_labels_final = [], []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch)
            val_probs_final.extend(preds.cpu().numpy().tolist())
            val_labels_final.extend(y_batch.numpy().tolist())

    best_thresh, best_f1_thresh = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.05):
        pbin = [1 if p > t else 0 for p in val_probs_final]
        f1_t = f1_score(val_labels_final, pbin, zero_division=0)
        if f1_t > best_f1_thresh:
            best_f1_thresh = f1_t
            best_thresh = t

    # ---- 测试集评估 ----
    test_probs, test_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch)
            test_probs.extend(preds.cpu().numpy().tolist())
            test_labels.extend(y_batch.numpy().tolist())

    test_preds_bin = [1 if p > best_thresh else 0 for p in test_probs]
    acc = accuracy_score(test_labels, test_preds_bin)
    prec = precision_score(test_labels, test_preds_bin, zero_division=0)
    rec = recall_score(test_labels, test_preds_bin, zero_division=0)
    f1 = f1_score(test_labels, test_preds_bin, zero_division=0)
    try:
        auc = roc_auc_score(test_labels, test_probs) if len(set(test_labels)) > 1 else 0.0
    except Exception:
        auc = 0.0

    metrics = {
        'accuracy': acc, 'precision': prec, 'recall': rec,
        'f1': f1, 'auc': auc, 'threshold': best_thresh,
    }
    print(f"  [{model_name} seed={seed}] 测试结果: Acc={acc:.4f} P={prec:.4f} "
          f"R={rec:.4f} F1={f1:.4f} AUC={auc:.4f}")

    return metrics, dict(history)


# ── 绘图函数 ──────────────────────────────────────────────────────────

def plot_training_curves(all_histories, save_dir):
    """为每个模型绘制训练曲线（所有种子叠加），并保存"""
    model_names = sorted(all_histories.keys())
    fig, axes = plt.subplots(len(model_names), 2, figsize=(14, 5 * len(model_names)))
    if len(model_names) == 1:
        axes = axes[np.newaxis, :]

    for idx, mname in enumerate(model_names):
        ax_loss = axes[idx, 0]
        ax_acc = axes[idx, 1]
        for seed, hist in all_histories[mname].items():
            epochs = range(1, len(hist['train_loss']) + 1)
            ax_loss.plot(epochs, hist['train_loss'], alpha=0.5, label=f'train s={seed}')
            ax_loss.plot(epochs, hist['val_loss'], '--', alpha=0.5, label=f'val s={seed}')
            ax_acc.plot(epochs, hist['train_acc'], alpha=0.5, label=f'train s={seed}')
            ax_acc.plot(epochs, hist['val_acc'], '--', alpha=0.5, label=f'val s={seed}')
        ax_loss.set_title(f'{mname} - Loss')
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Loss')
        ax_loss.legend(fontsize=7)
        ax_loss.grid(True)
        ax_acc.set_title(f'{mname} - Accuracy')
        ax_acc.set_xlabel('Epoch')
        ax_acc.set_ylabel('Accuracy')
        ax_acc.legend(fontsize=7)
        ax_acc.grid(True)

    plt.tight_layout()
    path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"训练曲线已保存: {path}")


def plot_metric_comparison(summary, save_dir):
    """绘制各模型指标对比柱状图"""
    metrics_keys = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    model_names = list(summary.keys())
    x = np.arange(len(metrics_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, mname in enumerate(model_names):
        means = [summary[mname][k]['mean'] for k in metrics_keys]
        stds = [summary[mname][k]['std'] for k in metrics_keys]
        ax.bar(x + i * width, means, width, yerr=stds, label=mname, capsize=3)

    ax.set_ylabel('Score')
    ax.set_title('Model Comparison (mean +/- std over 5 seeds)')
    ax.set_xticks(x + width)
    ax.set_xticklabels([k.upper() for k in metrics_keys])
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'metric_comparison.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"指标对比图已保存: {path}")


# ── 表格生成 ──────────────────────────────────────────────────────────

def generate_markdown_table(summary, save_dir):
    """生成 Markdown 对比表格"""
    lines = []
    lines.append("# 大规模训练实验结果对比")
    lines.append("")
    lines.append(f"- 训练样本: 280 (增强后)")
    lines.append(f"- Epochs: {EPOCHS}, Early Stopping Patience: {EARLY_STOP_PATIENCE}")
    lines.append(f"- Dropout: {DROPOUT_RATE}, L2 (weight_decay): {WEIGHT_DECAY}")
    lines.append(f"- 随机种子: {SEEDS}")
    lines.append("")
    header = "| Model | Accuracy | Precision | Recall | F1 | AUC |"
    sep = "|-------|----------|-----------|--------|-----|-----|"
    lines.append(header)
    lines.append(sep)
    for mname in summary:
        s = summary[mname]
        row = (f"| {mname} "
               f"| {s['accuracy']['mean']:.4f} +/- {s['accuracy']['std']:.4f} "
               f"| {s['precision']['mean']:.4f} +/- {s['precision']['std']:.4f} "
               f"| {s['recall']['mean']:.4f} +/- {s['recall']['std']:.4f} "
               f"| {s['f1']['mean']:.4f} +/- {s['f1']['std']:.4f} "
               f"| {s['auc']['mean']:.4f} +/- {s['auc']['std']:.4f} |")
        lines.append(row)
    lines.append("")

    path = os.path.join(save_dir, 'comparison_table.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"Markdown 表格已保存: {path}")


def generate_latex_table(summary, save_dir):
    """生成 LaTeX 对比表格"""
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Large-Scale Training Results (mean $\pm$ std over 5 seeds)}")
    lines.append(r"\label{tab:large_scale}")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & Accuracy & Precision & Recall & F1 & AUC \\")
    lines.append(r"\midrule")
    for mname in summary:
        s = summary[mname]
        row = (f"{mname} "
               f"& ${s['accuracy']['mean']:.4f} \\pm {s['accuracy']['std']:.4f}$ "
               f"& ${s['precision']['mean']:.4f} \\pm {s['precision']['std']:.4f}$ "
               f"& ${s['recall']['mean']:.4f} \\pm {s['recall']['std']:.4f}$ "
               f"& ${s['f1']['mean']:.4f} \\pm {s['f1']['std']:.4f}$ "
               f"& ${s['auc']['mean']:.4f} \\pm {s['auc']['std']:.4f}$ \\\\")
        lines.append(row)
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    path = os.path.join(save_dir, 'comparison_table.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"LaTeX 表格已保存: {path}")


# ── 主函数 ────────────────────────────────────────────────────────────

def main():
    warnings.filterwarnings('ignore')
    os.makedirs(RESULT_DIR, exist_ok=True)
    device = get_device()
    print(f"设备: {device}")

    # 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    class_weights = compute_class_weights(y_train)
    train_loader, val_loader, test_loader = make_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    model_names = ['CNN', 'LSTM', 'GRU']
    # 存储所有结果
    all_results = {m: [] for m in model_names}       # list of metric dicts
    all_histories = {m: {} for m in model_names}      # seed -> history

    total_start = time.time()

    for mname in model_names:
        print(f"\n{'='*70}")
        print(f"  模型: {mname}")
        print(f"{'='*70}")
        for seed in SEEDS:
            print(f"\n--- Seed {seed} ---")
            metrics, history = train_single_run(
                model_name=mname,
                seed=seed,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                class_weights=class_weights,
                device=device,
                save_dir=RESULT_DIR,
            )
            all_results[mname].append(metrics)
            all_histories[mname][seed] = history

    total_time = time.time() - total_start
    print(f"\n总训练时间: {total_time:.1f} 秒")

    # ── 汇总统计 ──────────────────────────────────────────────────────
    summary = {}
    metric_keys = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    for mname in model_names:
        summary[mname] = {}
        for k in metric_keys:
            vals = [r[k] for r in all_results[mname]]
            summary[mname][k] = {
                'mean': float(np.mean(vals)),
                'std': float(np.std(vals)),
                'values': [float(v) for v in vals],
            }

    # 保存原始结果 JSON
    json_path = os.path.join(RESULT_DIR, 'all_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': {m: {k: {'mean': v['mean'], 'std': v['std']}
                            for k, v in summary[m].items()}
                        for m in summary},
            'raw': {m: all_results[m] for m in all_results},
            'config': {
                'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
                'lr': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY,
                'dropout': DROPOUT_RATE, 'patience': EARLY_STOP_PATIENCE,
                'seeds': SEEDS, 'focal_alpha': FOCAL_ALPHA,
                'focal_gamma': FOCAL_GAMMA,
            },
            'total_time_sec': total_time,
        }, f, indent=2, ensure_ascii=False)
    print(f"结果 JSON 已保存: {json_path}")

    # ── 找到并保存全局最佳模型 ────────────────────────────────────────
    best_model_name, best_seed, best_f1 = None, None, -1
    for mname in model_names:
        for i, seed in enumerate(SEEDS):
            if all_results[mname][i]['f1'] > best_f1:
                best_f1 = all_results[mname][i]['f1']
                best_model_name = mname
                best_seed = seed
    if best_model_name:
        src = os.path.join(RESULT_DIR, f"{best_model_name}_seed{best_seed}", 'best_model.pth')
        dst = os.path.join(RESULT_DIR, 'overall_best_model.pth')
        if os.path.exists(src):
            import shutil
            shutil.copy2(src, dst)
            print(f"全局最佳模型: {best_model_name} (seed={best_seed}, F1={best_f1:.4f}) -> {dst}")

    # ── 生成图表和表格 ────────────────────────────────────────────────
    plot_training_curves(all_histories, RESULT_DIR)
    plot_metric_comparison(summary, RESULT_DIR)
    generate_markdown_table(summary, RESULT_DIR)
    generate_latex_table(summary, RESULT_DIR)

    # ── 打印最终汇总 ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  最终结果汇总 (mean +/- std)")
    print(f"{'='*70}")
    print(f"{'Model':<8} {'Accuracy':<18} {'Precision':<18} {'Recall':<18} {'F1':<18} {'AUC':<18}")
    print("-" * 98)
    for mname in model_names:
        s = summary[mname]
        print(f"{mname:<8} "
              f"{s['accuracy']['mean']:.4f}+/-{s['accuracy']['std']:.4f}  "
              f"{s['precision']['mean']:.4f}+/-{s['precision']['std']:.4f}  "
              f"{s['recall']['mean']:.4f}+/-{s['recall']['std']:.4f}  "
              f"{s['f1']['mean']:.4f}+/-{s['f1']['std']:.4f}  "
              f"{s['auc']['mean']:.4f}+/-{s['auc']['std']:.4f}")
    print(f"{'='*70}")
    print(f"所有结果已保存到: {RESULT_DIR}")
    print("完成!")


if __name__ == '__main__':
    main()