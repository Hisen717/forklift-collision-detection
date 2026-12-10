"""
Quick Baseline Comparison Experiment
快速对比实验：使用小规模数据快速验证基线方法

目标：
- 快速训练（20 epochs）
- 小数据集（1000样本）
- 生成初步对比结果
- 为论文撰写提供依据
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
import json
import os
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys

# 添加路径
sys.path.append('./analysis/fusion')

from baseline_methods import SimpleFusion, MMFormer, MBT


@dataclass
class QuickConfig:
    """快速实验配置"""
    batch_size: int = 32
    num_epochs: int = 20  # 快速训练
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 数据配置（小规模）
    num_samples: int = 1000
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 模型配置
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 3
    dropout: float = 0.1
    num_risk_classes: int = 5

    # Early stopping
    patience: int = 5

    # 随机种子（用于多次实验）
    seeds: List[int] = None

    def __post_init__(self):
        if self.seeds is None:
            self.seeds = [42, 123, 456]  # 3次实验


@dataclass
class QuickMetrics:
    """快速实验指标"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc: float
    inference_time_ms: float
    num_parameters: int
    training_time_s: float


class QuickMultimodalDataset(Dataset):
    """快速实验用的模拟数据集"""

    def __init__(
        self,
        num_samples: int,
        temporal_len: int = 16,
        d_model: int = 256,
        num_risk_classes: int = 5,
        seed: int = 42
    ):
        super().__init__()
        np.random.seed(seed)
        torch.manual_seed(seed)

        # 生成模拟特征
        self.video_features = torch.randn(num_samples, temporal_len, d_model)
        self.sensor_features = torch.randn(num_samples, temporal_len, d_model)
        self.env_features = torch.randn(num_samples, d_model)

        # 生成标签（基于特征的简单规则，确保有一定的相关性）
        video_score = self.video_features.mean(dim=(1, 2))
        sensor_score = self.sensor_features.mean(dim=(1, 2))
        env_score = self.env_features.mean(dim=1)

        # 组合得分
        combined_score = 0.4 * video_score + 0.4 * sensor_score + 0.2 * env_score

        # 碰撞标签（二分类）
        self.collision_labels = (torch.sigmoid(combined_score) > 0.5).float()

        # 风险等级标签（多分类）
        normalized_score = (combined_score - combined_score.min()) / (
            combined_score.max() - combined_score.min() + 1e-8
        )
        self.risk_labels = (normalized_score * (num_risk_classes - 1)).long()

    def __len__(self):
        return len(self.video_features)

    def __getitem__(self, idx):
        return {
            'video': self.video_features[idx],
            'sensor': self.sensor_features[idx],
            'env': self.env_features[idx],
            'collision_label': self.collision_labels[idx],
            'risk_label': self.risk_labels[idx]
        }


def set_seed(seed: int):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion_collision: nn.Module,
    criterion_risk: nn.Module,
    optimizer: optim.Optimizer,
    device: str
) -> float:
    """训练一个epoch"""
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        video = batch['video'].to(device)
        sensor = batch['sensor'].to(device)
        env = batch['env'].to(device)
        collision_label = batch['collision_label'].to(device).unsqueeze(1)
        risk_label = batch['risk_label'].to(device)

        optimizer.zero_grad()

        # 前向传播
        outputs = model(video, sensor, env)

        # 计算损失
        loss_collision = criterion_collision(outputs.collision_prob, collision_label)
        loss_risk = criterion_risk(outputs.risk_level, risk_label)
        loss = loss_collision + 0.5 * loss_risk

        # 反向传播
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str
) -> Tuple[float, float, float, float, float]:
    """评估模型"""
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            video = batch['video'].to(device)
            sensor = batch['sensor'].to(device)
            env = batch['env'].to(device)
            collision_label = batch['collision_label'].to(device)

            outputs = model(video, sensor, env)

            probs = outputs.collision_prob.cpu().numpy()
            preds = (probs > 0.5).astype(int)
            labels = collision_label.cpu().numpy()

            all_probs.extend(probs.flatten())
            all_preds.extend(preds.flatten())
            all_labels.extend(labels.flatten())

    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', zero_division=0
    )

    # 处理AUC计算（如果只有一个类别，返回0.5）
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.5

    return accuracy, precision, recall, f1, auc


def measure_inference_time(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    num_iterations: int = 50
) -> float:
    """测量推理时间（ms/sample）"""
    model.eval()
    times = []

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_iterations:
                break

            video = batch['video'].to(device)
            sensor = batch['sensor'].to(device)
            env = batch['env'].to(device)

            # 预热
            if i < 5:
                _ = model(video, sensor, env)
                continue

            # 测量时间
            start_time = time.time()
            _ = model(video, sensor, env)
            if device == 'cuda':
                torch.cuda.synchronize()
            end_time = time.time()

            batch_time = (end_time - start_time) * 1000  # 转换为毫秒
            times.append(batch_time / video.size(0))  # 每个样本的时间

    return np.mean(times) if times else 0.0


def train_single_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: QuickConfig
) -> Tuple[QuickMetrics, Dict]:
    """训练单个模型"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    device = config.device
    model = model.to(device)

    # 损失函数
    criterion_collision = nn.BCELoss()
    criterion_risk = nn.CrossEntropyLoss()

    # 优化器
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # 训练
    best_val_f1 = 0.0
    best_model_state = None
    patience_counter = 0
    training_start_time = time.time()

    train_losses = []
    val_f1_scores = []

    for epoch in range(config.num_epochs):
        # 训练
        train_loss = train_epoch(
            model, train_loader, criterion_collision, criterion_risk, optimizer, device
        )
        train_losses.append(train_loss)

        # 验证
        val_acc, val_prec, val_rec, val_f1, val_auc = evaluate(model, val_loader, device)
        val_f1_scores.append(val_f1)

        print(f"Epoch {epoch+1:2d}/{config.num_epochs} - "
              f"Loss: {train_loss:.4f}, Val F1: {val_f1:.4f}, Val AUC: {val_auc:.4f}")

        # 保存最佳模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= config.patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    training_time = time.time() - training_start_time

    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 测试集评估
    test_acc, test_prec, test_rec, test_f1, test_auc = evaluate(model, test_loader, device)

    # 测量推理时间
    inference_time = measure_inference_time(model, test_loader, device)

    # 参数量
    num_params = sum(p.numel() for p in model.parameters())

    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {test_prec:.4f}")
    print(f"  Recall:    {test_rec:.4f}")
    print(f"  F1 Score:  {test_f1:.4f}")
    print(f"  AUC:       {test_auc:.4f}")
    print(f"  Inference: {inference_time:.2f} ms/sample")
    print(f"  Params:    {num_params:,}")
    print(f"  Time:      {training_time:.1f} s")

    metrics = QuickMetrics(
        accuracy=test_acc,
        precision=test_prec,
        recall=test_rec,
        f1_score=test_f1,
        auc=test_auc,
        inference_time_ms=inference_time,
        num_parameters=num_params,
        training_time_s=training_time
    )

    training_curves = {
        'train_losses': train_losses,
        'val_f1_scores': val_f1_scores
    }

    return metrics, training_curves


def run_multiple_seeds(
    model_name: str,
    model_class,
    model_kwargs: Dict,
    config: QuickConfig
) -> Tuple[Dict, List[Dict]]:
    """运行多个随机种子的实验"""
    print(f"\n{'='*70}")
    print(f"Running {model_name} with {len(config.seeds)} different seeds")
    print(f"{'='*70}")

    all_metrics = []
    all_curves = []

    for seed_idx, seed in enumerate(config.seeds):
        print(f"\n--- Seed {seed_idx+1}/{len(config.seeds)}: {seed} ---")
        set_seed(seed)

        # 创建数据集
        full_dataset = QuickMultimodalDataset(
            num_samples=config.num_samples,
            temporal_len=16,
            d_model=config.d_model,
            num_risk_classes=config.num_risk_classes,
            seed=seed
        )

        # 划分数据集
        train_size = int(config.train_ratio * len(full_dataset))
        val_size = int(config.val_ratio * len(full_dataset))
        test_size = len(full_dataset) - train_size - val_size

        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(seed)
        )

        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

        # 创建模型
        model = model_class(**model_kwargs)

        # 训练
        metrics, curves = train_single_model(
            f"{model_name}_seed{seed}",
            model,
            train_loader,
            val_loader,
            test_loader,
            config
        )

        all_metrics.append(asdict(metrics))
        all_curves.append(curves)

    # 计算均值和标准差
    metrics_summary = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        metrics_summary[key] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'values': values
        }

    return metrics_summary, all_curves


def main():
    """主函数"""
    config = QuickConfig()

    print("="*70)
    print("Quick Baseline Comparison Experiment")
    print("="*70)
    print(f"Device: {config.device}")
    print(f"Samples: {config.num_samples}")
    print(f"Epochs: {config.num_epochs}")
    print(f"Seeds: {config.seeds}")

    # 定义所有模型
    models_config = {
        'SimpleFusion': (SimpleFusion, {
            'video_dim': config.d_model,
            'sensor_dim': config.d_model,
            'env_dim': config.d_model,
            'dropout': config.dropout,
            'num_risk_classes': config.num_risk_classes
        }),
        'MMFormer': (MMFormer, {
            'd_model': config.d_model,
            'num_heads': config.num_heads,
            'num_layers': config.num_layers,
            'dropout': config.dropout,
            'num_risk_classes': config.num_risk_classes
        }),
        'MBT': (MBT, {
            'd_model': config.d_model,
            'num_heads': config.num_heads,
            'num_bottleneck_tokens': 4,
            'num_layers': config.num_layers,
            'dropout': config.dropout,
            'num_risk_classes': config.num_risk_classes
        })
    }

    # 运行所有模型
    all_results = {}
    all_training_curves = {}

    for model_name, (model_class, model_kwargs) in models_config.items():
        metrics_summary, curves = run_multiple_seeds(
            model_name, model_class, model_kwargs, config
        )
        all_results[model_name] = metrics_summary
        all_training_curves[model_name] = curves

    # 保存结果
    output_dir = "./results/baselines/quick_experiment"
    os.makedirs(output_dir, exist_ok=True)

    # 保存JSON结果
    results_file = os.path.join(output_dir, "performance_metrics.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"Results saved to: {results_file}")
    print(f"{'='*70}")

    # 生成对比表格
    generate_comparison_tables(all_results, output_dir)

    # 生成训练曲线图
    plot_training_curves(all_training_curves, output_dir)

    print(f"\nAll outputs saved to: {output_dir}")


def generate_comparison_tables(results: Dict, output_dir: str):
    """生成对比表格"""

    # Markdown表格
    md_content = "# Quick Baseline Comparison Results\n\n"
    md_content += "## Performance Metrics (Mean ± Std)\n\n"
    md_content += "| Method | Accuracy | Precision | Recall | F1 Score | AUC | Inference (ms) | Parameters |\n"
    md_content += "|--------|----------|-----------|--------|----------|-----|----------------|------------|\n"

    for method, metrics in results.items():
        md_content += f"| {method} | "
        md_content += f"{metrics['accuracy']['mean']:.4f}±{metrics['accuracy']['std']:.4f} | "
        md_content += f"{metrics['precision']['mean']:.4f}±{metrics['precision']['std']:.4f} | "
        md_content += f"{metrics['recall']['mean']:.4f}±{metrics['recall']['std']:.4f} | "
        md_content += f"{metrics['f1_score']['mean']:.4f}±{metrics['f1_score']['std']:.4f} | "
        md_content += f"{metrics['auc']['mean']:.4f}±{metrics['auc']['std']:.4f} | "
        md_content += f"{metrics['inference_time_ms']['mean']:.2f}±{metrics['inference_time_ms']['std']:.2f} | "
        md_content += f"{int(metrics['num_parameters']['mean']):,} |\n"

    md_file = os.path.join(output_dir, "comparison_table.md")
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(md_content)

    print(f"Markdown table saved: {md_file}")

    # LaTeX表格
    latex_content = "\\begin{table}[h]\n"
    latex_content += "\\centering\n"
    latex_content += "\\caption{Quick Baseline Comparison Results (Mean $\\pm$ Std)}\n"
    latex_content += "\\label{tab:quick_baseline_comparison}\n"
    latex_content += "\\begin{tabular}{lccccccc}\n"
    latex_content += "\\hline\n"
    latex_content += "Method & Acc. & Prec. & Rec. & F1 & AUC & Time (ms) & Params \\\\\n"
    latex_content += "\\hline\n"

    for method, metrics in results.items():
        latex_content += f"{method} & "
        latex_content += f"{metrics['accuracy']['mean']:.3f}$\\pm${metrics['accuracy']['std']:.3f} & "
        latex_content += f"{metrics['precision']['mean']:.3f}$\\pm${metrics['precision']['std']:.3f} & "
        latex_content += f"{metrics['recall']['mean']:.3f}$\\pm${metrics['recall']['std']:.3f} & "
        latex_content += f"{metrics['f1_score']['mean']:.3f}$\\pm${metrics['f1_score']['std']:.3f} & "
        latex_content += f"{metrics['auc']['mean']:.3f}$\\pm${metrics['auc']['std']:.3f} & "
        latex_content += f"{metrics['inference_time_ms']['mean']:.1f} & "
        latex_content += f"{metrics['num_parameters']['mean']/1e6:.2f}M \\\\\n"

    latex_content += "\\hline\n"
    latex_content += "\\end{tabular}\n"
    latex_content += "\\end{table}\n"

    latex_file = os.path.join(output_dir, "comparison_table.tex")
    with open(latex_file, 'w', encoding='utf-8') as f:
        f.write(latex_content)

    print(f"LaTeX table saved: {latex_file}")


def plot_training_curves(all_curves: Dict, output_dir: str):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'SimpleFusion': 'blue', 'MMFormer': 'green', 'MBT': 'red'}

    for method, curves_list in all_curves.items():
        color = colors.get(method, 'black')

        # 计算平均曲线
        max_len = max(len(c['train_losses']) for c in curves_list)

        # 训练损失
        all_losses = []
        for curves in curves_list:
            losses = curves['train_losses'] + [curves['train_losses'][-1]] * (max_len - len(curves['train_losses']))
            all_losses.append(losses)
        mean_losses = np.mean(all_losses, axis=0)
        std_losses = np.std(all_losses, axis=0)

        epochs = range(1, len(mean_losses) + 1)
        axes[0].plot(epochs, mean_losses, label=method, color=color, linewidth=2)
        axes[0].fill_between(epochs, mean_losses - std_losses, mean_losses + std_losses,
                            color=color, alpha=0.2)

        # 验证F1
        all_f1 = []
        for curves in curves_list:
            f1 = curves['val_f1_scores'] + [curves['val_f1_scores'][-1]] * (max_len - len(curves['val_f1_scores']))
            all_f1.append(f1)
        mean_f1 = np.mean(all_f1, axis=0)
        std_f1 = np.std(all_f1, axis=0)

        axes[1].plot(epochs, mean_f1, label=method, color=color, linewidth=2)
        axes[1].fill_between(epochs, mean_f1 - std_f1, mean_f1 + std_f1,
                            color=color, alpha=0.2)

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title('Training Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation F1 Score')
    axes[1].set_title('Validation F1 Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    curve_file = os.path.join(output_dir, "training_curves.png")
    plt.savefig(curve_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Training curves saved: {curve_file}")


if __name__ == "__main__":
    main()
