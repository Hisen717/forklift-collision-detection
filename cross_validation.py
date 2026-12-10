"""
交叉验证与统计显著性检验
实现5折分层交叉验证和多随机种子实验
使用PyTorch实现
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class SimpleCNN(nn.Module):
    """简单的1D CNN模型用于IMU数据分类"""
    def __init__(self, input_channels=6, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 12, 64)  # 50 -> 25 -> 12
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, timesteps, features) -> (batch, features, timesteps)
        x = x.transpose(1, 2)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def train_model(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def evaluate_model(model, X, y, device):
    """评估模型性能"""
    model.eval()
    X_tensor = torch.FloatTensor(X).to(device)

    with torch.no_grad():
        outputs = model(X_tensor)
        y_pred_proba = torch.softmax(outputs, dim=1).cpu().numpy()
        y_pred = np.argmax(y_pred_proba, axis=1)

    metrics = {
        'accuracy': float(accuracy_score(y, y_pred)),
        'precision': float(precision_score(y, y_pred, average='weighted', zero_division=0)),
        'recall': float(recall_score(y, y_pred, average='weighted', zero_division=0)),
        'f1': float(f1_score(y, y_pred, average='weighted', zero_division=0)),
    }

    # 计算AUC（仅对二分类）
    if len(np.unique(y)) == 2:
        try:
            metrics['auc'] = float(roc_auc_score(y, y_pred_proba[:, 1]))
        except:
            metrics['auc'] = 0.0

    return metrics, y_pred


def cross_validation_experiment(X, y, n_splits=5, random_seed=42):
    """
    5折分层交叉验证
    """
    print(f"\n{'='*60}")
    print(f"5折分层交叉验证 (随机种子={random_seed})")
    print(f"{'='*60}")

    # 设置随机种子
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建分层K折
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n--- Fold {fold_idx + 1}/{n_splits} ---")

        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]

        print(f"训练集: {X_train_fold.shape[0]} 样本, 类别分布: {np.bincount(y_train_fold)}")
        print(f"验证集: {X_val_fold.shape[0]} 样本, 类别分布: {np.bincount(y_val_fold)}")

        # 构建模型
        model = SimpleCNN(input_channels=X.shape[2], num_classes=len(np.unique(y))).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # 创建数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_fold),
            torch.LongTensor(y_train_fold)
        )
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

        # 训练模型
        for epoch in range(50):
            train_loss = train_model(model, train_loader, criterion, optimizer, device)

        # 评估
        train_metrics, _ = evaluate_model(model, X_train_fold, y_train_fold, device)
        val_metrics, y_pred = evaluate_model(model, X_val_fold, y_val_fold, device)

        print(f"训练集 - Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}")
        print(f"验证集 - Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}, AUC: {val_metrics.get('auc', 0):.4f}")

        fold_results.append({
            'fold': fold_idx + 1,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'train_size': int(X_train_fold.shape[0]),
            'val_size': int(X_val_fold.shape[0]),
            'confusion_matrix': confusion_matrix(y_val_fold, y_pred).tolist()
        })

    return fold_results


def multi_seed_experiment(X, y, n_seeds=5, base_seed=42):
    """
    多随机种子实验
    """
    print(f"\n{'='*60}")
    print(f"多随机种子实验 (n_seeds={n_seeds})")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_results = []

    for seed_idx in range(n_seeds):
        seed = base_seed + seed_idx
        print(f"\n{'='*40}")
        print(f"随机种子 {seed_idx + 1}/{n_seeds}: {seed}")
        print(f"{'='*40}")

        # 设置随机种子
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        # 划分训练集和验证集
        indices = np.arange(len(X))
        np.random.shuffle(indices)

        split_idx = int(0.8 * len(X))
        train_idx = indices[:split_idx]
        val_idx = indices[split_idx:]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_val = X[val_idx]
        y_val = y[val_idx]

        print(f"训练集: {X_train.shape[0]} 样本")
        print(f"验证集: {X_val.shape[0]} 样本")

        # 构建和训练模型
        model = SimpleCNN(input_channels=X.shape[2], num_classes=len(np.unique(y))).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # 创建数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

        # 训练
        for epoch in range(50):
            train_loss = train_model(model, train_loader, criterion, optimizer, device)

        # 评估
        train_metrics, _ = evaluate_model(model, X_train, y_train, device)
        val_metrics, _ = evaluate_model(model, X_val, y_val, device)

        print(f"训练集 - Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}")
        print(f"验证集 - Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}, AUC: {val_metrics.get('auc', 0):.4f}")

        seed_results.append({
            'seed': seed,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        })

    return seed_results


def calculate_statistics(results, metric_key='val_metrics'):
    """计算统计量"""
    metrics_names = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    statistics = {}

    for metric_name in metrics_names:
        values = [r[metric_key].get(metric_name, 0) for r in results]

        if len(values) > 0:
            mean_val = np.mean(values)
            std_val = np.std(values, ddof=1) if len(values) > 1 else 0
            # 95% 置信区间 (t分布)
            if len(values) > 1:
                from scipy import stats
                ci = stats.t.interval(0.95, len(values)-1, loc=mean_val, scale=stats.sem(values))
            else:
                ci = (mean_val, mean_val)

            statistics[metric_name] = {
                'mean': float(mean_val),
                'std': float(std_val),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'ci_95_lower': float(ci[0]),
                'ci_95_upper': float(ci[1]),
                'values': [float(v) for v in values]
            }

    return statistics


def main():
    """主函数"""
    print("="*60)
    print("交叉验证与统计显著性检验")
    print("="*60)

    # 加载原始120窗口数据
    data_dir = './sensor_analysis/processed_data'
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
    y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))

    # 合并所有数据用于交叉验证
    X_all = np.concatenate([X_train, X_val, X_test], axis=0)
    y_all = np.concatenate([y_train, y_val, y_test], axis=0)

    print(f"\n总数据集: {X_all.shape[0]} 个窗口")
    print(f"类别分布: {np.bincount(y_all)}")

    # 任务1: 5折交叉验证
    cv_results = cross_validation_experiment(X_all, y_all, n_splits=5, random_seed=42)

    # 任务2: 多随机种子实验
    seed_results = multi_seed_experiment(X_all, y_all, n_seeds=5, base_seed=42)

    # 计算统计量
    cv_statistics = calculate_statistics(cv_results, metric_key='val_metrics')
    seed_statistics = calculate_statistics(seed_results, metric_key='val_metrics')

    # 保存结果
    output_dir = './sensor_analysis/results/cross_validation'
    os.makedirs(output_dir, exist_ok=True)

    # 保存交叉验证结果
    cv_output = {
        'experiment_type': '5-fold_stratified_cross_validation',
        'dataset_size': int(X_all.shape[0]),
        'n_folds': 5,
        'random_seed': 42,
        'timestamp': datetime.now().isoformat(),
        'fold_results': cv_results,
        'statistics': cv_statistics
    }

    with open(os.path.join(output_dir, 'cross_validation_results.json'), 'w') as f:
        json.dump(cv_output, f, indent=2)

    # 保存多种子结果
    seed_output = {
        'experiment_type': 'multi_seed_experiment',
        'dataset_size': int(X_all.shape[0]),
        'n_seeds': 5,
        'base_seed': 42,
        'timestamp': datetime.now().isoformat(),
        'seed_results': seed_results,
        'statistics': seed_statistics
    }

    with open(os.path.join(output_dir, 'multi_seed_results.json'), 'w') as f:
        json.dump(seed_output, f, indent=2)

    # 打印统计摘要
    print(f"\n{'='*60}")
    print("交叉验证统计摘要")
    print(f"{'='*60}")
    for metric, stats in cv_statistics.items():
        print(f"{metric.upper():12s}: {stats['mean']:.4f} ± {stats['std']:.4f} "
              f"(95% CI: [{stats['ci_95_lower']:.4f}, {stats['ci_95_upper']:.4f}])")

    print(f"\n{'='*60}")
    print("多随机种子统计摘要")
    print(f"{'='*60}")
    for metric, stats in seed_statistics.items():
        print(f"{metric.upper():12s}: {stats['mean']:.4f} ± {stats['std']:.4f} "
              f"(95% CI: [{stats['ci_95_lower']:.4f}, {stats['ci_95_upper']:.4f}])")

    print(f"\n结果已保存到: {output_dir}")
    print("  - cross_validation_results.json")
    print("  - multi_seed_results.json")

    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)


if __name__ == '__main__':
    main()
