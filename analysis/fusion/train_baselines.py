"""
Training Script for Baseline Methods Comparison
训练脚本：公平对比所有基线方法

实验设置：
- 相同的数据集划分
- 相同的训练超参数
- 相同的评估协议
- 记录性能指标、推理时间、内存占用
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
import psutil
import GPUtil

# 导入基线方法
from baseline_methods import SimpleFusion, MMFormer, MBT, BaselineOutput
from transformer_fusion import TransformerMultimodalFusion, MultimodalInput


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 16
    num_epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    num_workers: int = 4
    seed: int = 42

    # 数据配置
    num_samples: int = 5000
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 模型配置
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 3
    dropout: float = 0.1
    num_risk_classes: int = 5


@dataclass
class PerformanceMetrics:
    """性能指标"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc: float
    inference_time_ms: float  # 每个样本的推理时间（毫秒）
    memory_mb: float          # 内存占用（MB）
    num_parameters: int       # 参数量
    training_time_s: float    # 训练时间（秒）


class SimulatedMultimodalDataset(Dataset):
    """模拟多模态数据集"""

    def __init__(
        self,
        num_samples: int,
        temporal_len: int = 16,
        video_dim: int = 256,
        sensor_dim: int = 256,
        env_dim: int = 256,
        num_risk_classes: int = 5,
        seed: int = 42
    ):
        super().__init__()
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.num_samples = num_samples
        self.temporal_len = temporal_len
        self.video_dim = video_dim
        self.sensor_dim = sensor_dim
        self.env_dim = env_dim
        self.num_risk_classes = num_risk_classes

        # 生成模拟数据
        self.video_features = torch.randn(num_samples, temporal_len, video_dim)
        self.sensor_features = torch.randn(num_samples, temporal_len, sensor_dim)
        self.env_features = torch.randn(num_samples, env_dim)

        # 生成标签（基于特征的简单规则）
        video_score = self.video_features.mean(dim=(1, 2))
        sensor_score = self.sensor_features.mean(dim=(1, 2))
        env_score = self.env_features.mean(dim=1)

        combined_score = 0.4 * video_score + 0.4 * sensor_score + 0.2 * env_score
        self.collision_labels = (torch.sigmoid(combined_score) > 0.5).float()

        # 风险等级标签
        normalized_score = (combined_score - combined_score.min()) / (combined_score.max() - combined_score.min())
        self.risk_labels = (normalized_score * (num_risk_classes - 1)).long()

    def __len__(self):
        return self.num_samples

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


def get_memory_usage() -> float:
    """获取当前内存占用（MB）"""
    process = psutil.Process()
    mem_info = process.memory_info()
    return mem_info.rss / 1024 / 1024  # 转换为MB


def measure_inference_time(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    num_iterations: int = 100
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
            if i < 10:
                _ = model(video, sensor, env)
                continue

            # 测量时间
            start_time = time.time()
            _ = model(video, sensor, env)
            torch.cuda.synchronize() if device == 'cuda' else None
            end_time = time.time()

            batch_time = (end_time - start_time) * 1000  # 转换为毫秒
            times.append(batch_time / video.size(0))  # 每个样本的时间

    return np.mean(times)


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

    for batch in tqdm(dataloader, desc="Training", leave=False):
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
    auc = roc_auc_score(all_labels, all_probs)

    return accuracy, precision, recall, f1, auc


def train_and_evaluate_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: TrainingConfig
) -> PerformanceMetrics:
    """训练并评估单个模型"""
    print(f"\n{'='*70}")
    print(f"Training {model_name}")
    print(f"{'='*70}")

    device = config.device
    model = model.to(device)

    # 损失函数
    criterion_collision = nn.BCELoss()
    criterion_risk = nn.CrossEntropyLoss()

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )

    # 训练
    best_val_f1 = 0.0
    best_model_state = None
    training_start_time = time.time()

    for epoch in range(config.num_epochs):
        # 训练
        train_loss = train_epoch(
            model, train_loader, criterion_collision, criterion_risk, optimizer, device
        )

        # 验证
        val_acc, val_prec, val_rec, val_f1, val_auc = evaluate(model, val_loader, device)

        print(f"Epoch {epoch+1}/{config.num_epochs} - "
              f"Loss: {train_loss:.4f}, Val F1: {val_f1:.4f}, Val AUC: {val_auc:.4f}")

        # 保存最佳模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = model.state_dict().copy()

        scheduler.step(val_f1)

    training_time = time.time() - training_start_time

    # 加载最佳模型
    model.load_state_dict(best_model_state)

    # 测试集评估
    test_acc, test_prec, test_rec, test_f1, test_auc = evaluate(model, test_loader, device)

    # 测量推理时间
    inference_time = measure_inference_time(model, test_loader, device)

    # 获取内存占用
    memory_usage = get_memory_usage()

    # 参数量
    num_params = sum(p.numel() for p in model.parameters())

    print(f"\nTest Results:")
    print(f"  Accuracy: {test_acc:.4f}")
    print(f"  Precision: {test_prec:.4f}")
    print(f"  Recall: {test_rec:.4f}")
    print(f"  F1 Score: {test_f1:.4f}")
    print(f"  AUC: {test_auc:.4f}")
    print(f"  Inference Time: {inference_time:.2f} ms/sample")
    print(f"  Memory Usage: {memory_usage:.2f} MB")
    print(f"  Parameters: {num_params:,}")
    print(f"  Training Time: {training_time:.2f} s")

    return PerformanceMetrics(
        accuracy=test_acc,
        precision=test_prec,
        recall=test_rec,
        f1_score=test_f1,
        auc=test_auc,
        inference_time_ms=inference_time,
        memory_mb=memory_usage,
        num_parameters=num_params,
        training_time_s=training_time
    )


def main():
    """主函数"""
    # 配置
    config = TrainingConfig()
    set_seed(config.seed)

    print("="*70)
    print("Baseline Methods Comparison Experiment")
    print("="*70)
    print(f"Device: {config.device}")
    print(f"Batch Size: {config.batch_size}")
    print(f"Epochs: {config.num_epochs}")
    print(f"Learning Rate: {config.learning_rate}")

    # 创建数据集
    print("\nCreating datasets...")
    full_dataset = SimulatedMultimodalDataset(
        num_samples=config.num_samples,
        temporal_len=16,
        video_dim=config.d_model,
        sensor_dim=config.d_model,
        env_dim=config.d_model,
        num_risk_classes=config.num_risk_classes,
        seed=config.seed
    )

    # 划分数据集
    train_size = int(config.train_ratio * len(full_dataset))
    val_size = int(config.val_ratio * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(config.seed)
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # 定义所有模型
    models = {
        'SimpleFusion': SimpleFusion(
            video_dim=config.d_model,
            sensor_dim=config.d_model,
            env_dim=config.d_model,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        ),
        'MMFormer': MMFormer(
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        ),
        'MBT': MBT(
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_bottleneck_tokens=4,
            num_layers=config.num_layers,
            dropout=config.dropout,
            num_risk_classes=config.num_risk_classes
        )
    }

    # 训练并评估所有模型
    results = {}
    for model_name, model in models.items():
        metrics = train_and_evaluate_model(
            model_name, model, train_loader, val_loader, test_loader, config
        )
        results[model_name] = asdict(metrics)

    # 保存结果
    output_dir = "/c/Users/余海信/forklift-collision-detection/analysis/fusion/results/baselines"
    os.makedirs(output_dir, exist_ok=True)

    results_file = os.path.join(output_dir, "comparison_results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print("Results saved to:", results_file)
    print(f"{'='*70}")

    # 生成对比表格
    generate_comparison_table(results, output_dir)


def generate_comparison_table(results: Dict, output_dir: str):
    """生成对比表格（Markdown和LaTeX格式）"""

    # Markdown表格
    md_table = "# Baseline Methods Comparison\n\n"
    md_table += "## Performance Metrics\n\n"
    md_table += "| Method | Accuracy | Precision | Recall | F1 Score | AUC | Inference Time (ms) | Memory (MB) | Parameters |\n"
    md_table += "|--------|----------|-----------|--------|----------|-----|---------------------|-------------|------------|\n"

    for method, metrics in results.items():
        md_table += f"| {method} | "
        md_table += f"{metrics['accuracy']:.4f} | "
        md_table += f"{metrics['precision']:.4f} | "
        md_table += f"{metrics['recall']:.4f} | "
        md_table += f"{metrics['f1_score']:.4f} | "
        md_table += f"{metrics['auc']:.4f} | "
        md_table += f"{metrics['inference_time_ms']:.2f} | "
        md_table += f"{metrics['memory_mb']:.2f} | "
        md_table += f"{metrics['num_parameters']:,} |\n"

    # 保存Markdown
    md_file = os.path.join(output_dir, "comparison_table.md")
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(md_table)

    print(f"\nMarkdown table saved to: {md_file}")

    # LaTeX表格
    latex_table = "\\begin{table}[h]\n"
    latex_table += "\\centering\n"
    latex_table += "\\caption{Baseline Methods Comparison}\n"
    latex_table += "\\begin{tabular}{lcccccccc}\n"
    latex_table += "\\hline\n"
    latex_table += "Method & Acc. & Prec. & Rec. & F1 & AUC & Time (ms) & Mem. (MB) & Params \\\\\n"
    latex_table += "\\hline\n"

    for method, metrics in results.items():
        latex_table += f"{method} & "
        latex_table += f"{metrics['accuracy']:.3f} & "
        latex_table += f"{metrics['precision']:.3f} & "
        latex_table += f"{metrics['recall']:.3f} & "
        latex_table += f"{metrics['f1_score']:.3f} & "
        latex_table += f"{metrics['auc']:.3f} & "
        latex_table += f"{metrics['inference_time_ms']:.1f} & "
        latex_table += f"{metrics['memory_mb']:.1f} & "
        latex_table += f"{metrics['num_parameters']/1e6:.2f}M \\\\\n"

    latex_table += "\\hline\n"
    latex_table += "\\end{tabular}\n"
    latex_table += "\\end{table}\n"

    # 保存LaTeX
    latex_file = os.path.join(output_dir, "comparison_table.tex")
    with open(latex_file, 'w', encoding='utf-8') as f:
        f.write(latex_table)

    print(f"LaTeX table saved to: {latex_file}")


if __name__ == "__main__":
    main()
