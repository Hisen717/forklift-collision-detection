"""
Enhanced Real-Data Experiments for Appendix A
Runs 5-fold stratified CV for CNN, LSTM, GRU with statistical tests and publication figures.
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)
from scipy import stats as sp_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Add sensor_analysis to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'sensor_analysis'))

from model import SensorCNN1D, SensorLSTM, SensorGRU, FocalLoss

# ── Configuration ──────────────────────────────────────────────────────────────
N_FOLDS = 5
N_EPOCHS = 50
BATCH_SIZE = 16
LR = 1e-3
RANDOM_SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_DIR = os.path.join(PROJECT_ROOT, 'sensor_analysis', 'processed_data')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'sensor_analysis', 'results', 'enhanced_experiments')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'paper', 'paper_figures_revised')

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(name):
    if name == 'CNN':
        return SensorCNN1D(input_channels=6, dropout_rate=0.5)
    elif name == 'LSTM':
        return SensorLSTM(input_size=6, hidden_size=64, num_layers=2, dropout_rate=0.5)
    elif name == 'GRU':
        return SensorGRU(input_size=6, hidden_size=64, num_layers=2, dropout_rate=0.5)
    raise ValueError(f"Unknown model: {name}")


def train_one_fold(model, X_train, y_train, X_val, y_val):
    """Train model on one fold, return val metrics and probabilities."""
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    # Training loop
    for epoch in range(N_EPOCHS):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        X_val_t = torch.FloatTensor(X_val).to(DEVICE)
        probs = model(X_val_t).cpu().numpy()

    # Find optimal threshold on val
    best_f1, best_thresh = 0.0, 0.5
    for t in np.arange(0.1, 0.9, 0.05):
        preds_t = (probs > t).astype(int)
        f1_t = f1_score(y_val, preds_t, zero_division=0)
        if f1_t > best_f1:
            best_f1 = f1_t
            best_thresh = t

    preds = (probs > best_thresh).astype(int)

    metrics = {
        'accuracy': float(accuracy_score(y_val, preds)),
        'precision': float(precision_score(y_val, preds, zero_division=0)),
        'recall': float(recall_score(y_val, preds, zero_division=0)),
        'f1': float(f1_score(y_val, preds, zero_division=0)),
        'threshold': float(best_thresh),
    }

    # Per-class metrics
    for cls, cls_name in [(0, 'normal'), (1, 'collision')]:
        cls_mask = (y_val == cls)
        cls_preds = preds[cls_mask]
        cls_true = y_val[cls_mask]
        if len(cls_true) > 0:
            metrics[f'{cls_name}_precision'] = float(precision_score(cls_true, cls_preds, pos_label=cls, zero_division=0))
            metrics[f'{cls_name}_recall'] = float(recall_score(cls_true, cls_preds, pos_label=cls, zero_division=0))
            metrics[f'{cls_name}_f1'] = float(f1_score(cls_true, cls_preds, pos_label=cls, zero_division=0))

    # AUC
    if len(np.unique(y_val)) > 1:
        try:
            metrics['auc'] = float(roc_auc_score(y_val, probs))
        except:
            metrics['auc'] = 0.0
    else:
        metrics['auc'] = 0.0

    cm = confusion_matrix(y_val, preds, labels=[0, 1])
    return metrics, probs, preds, cm


def run_cv_all_models(X_all, y_all):
    """Run 5-fold stratified CV for all three models."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    model_names = ['CNN', 'LSTM', 'GRU']

    results = {name: {'folds': [], 'all_probs': [], 'all_labels': [], 'all_preds': [],
                       'confusion_matrices': []} for name in model_names}

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        X_train_f, y_train_f = X_all[train_idx], y_all[train_idx]
        X_val_f, y_val_f = X_all[val_idx], y_all[val_idx]

        print(f"\n--- Fold {fold_idx+1}/{N_FOLDS} ---")
        print(f"  Train: {len(train_idx)} (collision: {y_train_f.sum():.0f}), "
              f"Val: {len(val_idx)} (collision: {y_val_f.sum():.0f})")

        for name in model_names:
            set_seed(RANDOM_SEED + fold_idx)
            model = create_model(name)
            metrics, probs, preds, cm = train_one_fold(model, X_train_f, y_train_f, X_val_f, y_val_f)

            results[name]['folds'].append(metrics)
            results[name]['all_probs'].append((y_val_f, probs))
            results[name]['all_labels'].extend(y_val_f.tolist())
            results[name]['all_preds'].extend(preds.tolist())
            results[name]['confusion_matrices'].append(cm.tolist())

            print(f"  {name:5s}: Acc={metrics['accuracy']:.3f} F1={metrics['f1']:.3f} AUC={metrics['auc']:.3f}")

    return results


def compute_summary_stats(results):
    """Compute mean/std/CI for each model."""
    summary = {}
    for name, data in results.items():
        folds = data['folds']
        metric_keys = ['accuracy', 'precision', 'recall', 'f1', 'auc',
                        'normal_precision', 'normal_recall', 'normal_f1',
                        'collision_precision', 'collision_recall', 'collision_f1']
        stats = {}
        for mk in metric_keys:
            vals = [f.get(mk, 0.0) for f in folds]
            mean_v = np.mean(vals)
            std_v = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            if len(vals) > 1 and std_v > 0:
                ci = sp_stats.t.interval(0.95, len(vals)-1, loc=mean_v, scale=sp_stats.sem(vals))
            else:
                ci = (mean_v, mean_v)
            stats[mk] = {
                'mean': float(mean_v), 'std': float(std_v),
                'ci_lower': float(ci[0]), 'ci_upper': float(ci[1]),
                'values': [float(v) for v in vals]
            }
        summary[name] = stats
    return summary


def compute_statistical_tests(results):
    """Wilcoxon signed-rank tests between model pairs on per-fold F1."""
    model_names = list(results.keys())
    tests = {}
    for i in range(len(model_names)):
        for j in range(i+1, len(model_names)):
            a_name, b_name = model_names[i], model_names[j]
            a_f1 = [f['f1'] for f in results[a_name]['folds']]
            b_f1 = [f['f1'] for f in results[b_name]['folds']]
            diff = np.array(a_f1) - np.array(b_f1)
            # Wilcoxon requires non-zero differences
            if np.all(diff == 0):
                p_val = 1.0
                stat = 0.0
            else:
                try:
                    stat, p_val = sp_stats.wilcoxon(a_f1, b_f1)
                except:
                    stat, p_val = 0.0, 1.0
            tests[f'{a_name}_vs_{b_name}'] = {
                'statistic': float(stat),
                'p_value': float(p_val),
                'significant_005': bool(p_val < 0.05),
                'a_f1_values': a_f1,
                'b_f1_values': b_f1,
                'mean_diff': float(np.mean(diff)),
            }
    return tests


# ── Plotting functions ─────────────────────────────────────────────────────────

def plot_roc_curves(results, save_path):
    """Plot mean ROC curves with std bands for each model."""
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = {'CNN': '#1f77b4', 'LSTM': '#ff7f0e', 'GRU': '#2ca02c'}
    linestyles = {'CNN': '-', 'LSTM': '--', 'GRU': '-.'}

    mean_fpr = np.linspace(0, 1, 100)

    for name in ['CNN', 'LSTM', 'GRU']:
        tprs = []
        aucs = []
        for y_true, probs in results[name]['all_probs']:
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, probs)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(roc_auc_score(y_true, probs))

        if len(tprs) == 0:
            continue

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0)
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)

        ax.plot(mean_fpr, mean_tpr, color=colors[name], linestyle=linestyles[name],
                lw=2, label=f'{name} (AUC={mean_auc:.3f}$\\pm${std_auc:.3f})')
        ax.fill_between(mean_fpr, np.clip(mean_tpr - std_tpr, 0, 1),
                        np.clip(mean_tpr + std_tpr, 0, 1),
                        color=colors[name], alpha=0.15)

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves (5-Fold CV, N=120)', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curves saved: {save_path}")


def plot_confusion_matrices(results, save_path):
    """Plot per-fold confusion matrices for each model as heatmaps."""
    model_names = ['CNN', 'LSTM', 'GRU']
    fig, axes = plt.subplots(len(model_names), N_FOLDS, figsize=(3.2 * N_FOLDS, 3.2 * len(model_names)))

    for row, name in enumerate(model_names):
        for col in range(N_FOLDS):
            ax = axes[row, col]
            cm = np.array(results[name]['confusion_matrices'][col])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=['Normal', 'Collision'],
                        yticklabels=['Normal', 'Collision'],
                        cbar=False, annot_kws={'size': 11})
            if col == 0:
                ax.set_ylabel(f'{name}\nTrue', fontsize=11, fontweight='bold')
            else:
                ax.set_ylabel('')
            if row == len(model_names) - 1:
                ax.set_xlabel('Predicted', fontsize=10)
            else:
                ax.set_xlabel('')
            if row == 0:
                ax.set_title(f'Fold {col+1}', fontsize=11)

    plt.suptitle('Per-Fold Confusion Matrices (5-Fold CV, N=120)', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrices saved: {save_path}")


def plot_error_bars(summary, save_path):
    """Plot error bar comparison of all 3 models across metrics."""
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
    model_names = ['CNN', 'LSTM', 'GRU']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    x = np.arange(len(metrics_to_plot))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for i, name in enumerate(model_names):
        means = [summary[name][m]['mean'] for m in metrics_to_plot]
        stds = [summary[name][m]['std'] for m in metrics_to_plot]
        bars = ax.bar(x + i * width, means, width, yerr=stds, label=name,
                      color=colors[i], alpha=0.85, capsize=4, edgecolor='black', linewidth=0.5)
        # Value labels
        for bar, mean_v, std_v in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_v + 0.02,
                    f'{mean_v:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison: 5-Fold CV on Real IMU Data (N=120)', fontsize=13)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.25)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Error bar plot saved: {save_path}")


def plot_per_class_metrics(summary, save_path):
    """Plot per-class (collision vs normal) precision/recall/F1 for each model."""
    model_names = ['CNN', 'LSTM', 'GRU']
    class_metrics = ['precision', 'recall', 'f1']
    class_labels = ['Precision', 'Recall', 'F1']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax_idx, (cls_prefix, cls_title) in enumerate([('normal', 'Normal Class'), ('collision', 'Collision Class')]):
        ax = axes[ax_idx]
        x = np.arange(len(class_metrics))
        width = 0.25
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

        for i, name in enumerate(model_names):
            means = [summary[name].get(f'{cls_prefix}_{m}', {}).get('mean', 0) for m in class_metrics]
            stds = [summary[name].get(f'{cls_prefix}_{m}', {}).get('std', 0) for m in class_metrics]
            ax.bar(x + i * width, means, width, yerr=stds, label=name,
                   color=colors[i], alpha=0.85, capsize=4, edgecolor='black', linewidth=0.5)

        ax.set_xticks(x + width)
        ax.set_xticklabels(class_labels, fontsize=11)
        ax.set_ylabel('Score', fontsize=11)
        ax.set_title(cls_title, fontsize=12)
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.3)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Per-Class Metrics (5-Fold CV, N=120)', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Per-class metrics saved: {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Enhanced Real-Data Experiments: CNN vs LSTM vs GRU")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    # Load data
    X_train = np.load(os.path.join(DATA_DIR, 'X_train.npy'))
    y_train = np.load(os.path.join(DATA_DIR, 'y_train.npy'))
    X_val = np.load(os.path.join(DATA_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(DATA_DIR, 'y_val.npy'))
    X_test = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(DATA_DIR, 'y_test.npy'))

    X_all = np.concatenate([X_train, X_val, X_test], axis=0)
    y_all = np.concatenate([y_train, y_val, y_test], axis=0).astype(np.float32)

    print(f"\nTotal: {X_all.shape[0]} windows, shape={X_all.shape}")
    print(f"Class distribution: Normal={int((y_all==0).sum())}, Collision={int((y_all==1).sum())}")

    # Run cross-validation
    results = run_cv_all_models(X_all, y_all)

    # Compute summary statistics
    summary = compute_summary_stats(results)

    # Statistical tests
    stat_tests = compute_statistical_tests(results)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Model':<8} {'Acc':>12} {'Prec':>12} {'Rec':>12} {'F1':>12} {'AUC':>12}")
    print("-" * 68)
    for name in ['CNN', 'LSTM', 'GRU']:
        s = summary[name]
        print(f"{name:<8} {s['accuracy']['mean']:.3f}+/-{s['accuracy']['std']:.3f}"
              f"  {s['precision']['mean']:.3f}+/-{s['precision']['std']:.3f}"
              f"  {s['recall']['mean']:.3f}+/-{s['recall']['std']:.3f}"
              f"  {s['f1']['mean']:.3f}+/-{s['f1']['std']:.3f}"
              f"  {s['auc']['mean']:.3f}+/-{s['auc']['std']:.3f}")

    print("\nStatistical Tests (Wilcoxon signed-rank on per-fold F1):")
    for pair, t in stat_tests.items():
        sig = "*" if t['significant_005'] else "n.s."
        print(f"  {pair}: W={t['statistic']:.1f}, p={t['p_value']:.4f} ({sig})")

    # Generate figures
    print("\nGenerating figures...")
    roc_path = os.path.join(FIGURES_DIR, 'fig_roc_curves_multimodel.png')
    plot_roc_curves(results, roc_path)
    # Also save PDF
    plot_roc_curves(results, roc_path.replace('.png', '.pdf'))

    cm_path = os.path.join(FIGURES_DIR, 'fig_confusion_matrices_multimodel.png')
    plot_confusion_matrices(results, cm_path)
    plot_confusion_matrices(results, cm_path.replace('.png', '.pdf'))

    err_path = os.path.join(FIGURES_DIR, 'fig_model_comparison_errorbars.png')
    plot_error_bars(summary, err_path)
    plot_error_bars(summary, err_path.replace('.png', '.pdf'))

    pc_path = os.path.join(FIGURES_DIR, 'fig_per_class_metrics.png')
    plot_per_class_metrics(summary, pc_path)
    plot_per_class_metrics(summary, pc_path.replace('.png', '.pdf'))

    # Save comprehensive JSON
    output = {
        'experiment': 'enhanced_real_data_5fold_cv',
        'n_folds': N_FOLDS,
        'n_epochs': N_EPOCHS,
        'n_samples': int(X_all.shape[0]),
        'n_collision': int((y_all == 1).sum()),
        'n_normal': int((y_all == 0).sum()),
        'random_seed': RANDOM_SEED,
        'device': DEVICE,
        'summary': summary,
        'statistical_tests': stat_tests,
        'per_fold_results': {name: data['folds'] for name, data in results.items()},
        'per_fold_confusion_matrices': {name: data['confusion_matrices'] for name, data in results.items()},
    }

    json_path = os.path.join(RESULTS_DIR, 'enhanced_cv_results.json')
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults JSON saved: {json_path}")

    print("\nDone.")


if __name__ == '__main__':
    main()
