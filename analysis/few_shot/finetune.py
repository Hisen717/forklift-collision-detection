"""
Few-Shot微调脚本
在预训练模型基础上进行少样本微调
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import argparse
import os
from typing import Dict, List, Tuple
import json
import numpy as np
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from few_shot.prototypical_networks import PrototypicalNetwork, TransductivePrototypicalNetwork
from few_shot.meta_learning import MAMLOptimizer, ReptileOptimizer, MetaLearningTrainer
from few_shot.fast_adaptation import FastAdaptationModule
from few_shot.contrastive_learning import MultiModalEncoder


class FewShotTaskSampler:
    """Few-Shot任务采样器"""

    def __init__(
        self,
        data_dir: str,
        n_way: int = 5,
        n_support: int = 5,
        n_query: int = 15,
        n_tasks: int = 100
    ):
        self.data_dir = data_dir
        self.n_way = n_way
        self.n_support = n_support
        self.n_query = n_query
        self.n_tasks = n_tasks

        # 加载数据
        self.data, self.labels = self._load_data()

    def _load_data(self) -> Tuple[Dict, np.ndarray]:
        """加载数据（这里使用模拟数据）"""
        # 实际应用中应该从文件加载
        n_samples = 1000
        data = {
            'video': torch.randn(n_samples, 2048),
            'imu': torch.randn(n_samples, 100, 3),
            'audio': torch.randn(n_samples, 512)
        }
        labels = torch.randint(0, 20, (n_samples,))
        return data, labels

    def sample_task(self) -> Tuple[Dict, torch.Tensor, Dict, torch.Tensor]:
        """采样一个few-shot任务"""
        # 随机选择n_way个类别
        unique_labels = torch.unique(self.labels)
        selected_classes = np.random.choice(
            unique_labels.numpy(),
            size=self.n_way,
            replace=False
        )

        support_data = {'video': [], 'imu': [], 'audio': []}
        support_labels = []
        query_data = {'video': [], 'imu': [], 'audio': []}
        query_labels = []

        for new_label, original_label in enumerate(selected_classes):
            # 获取该类的所有样本
            class_indices = (self.labels == original_label).nonzero(as_tuple=True)[0]

            # 随机选择support和query样本
            selected_indices = np.random.choice(
                class_indices.numpy(),
                size=self.n_support + self.n_query,
                replace=False
            )

            support_indices = selected_indices[:self.n_support]
            query_indices = selected_indices[self.n_support:]

            # Support集
            for idx in support_indices:
                support_data['video'].append(self.data['video'][idx])
                support_data['imu'].append(self.data['imu'][idx])
                support_data['audio'].append(self.data['audio'][idx])
                support_labels.append(new_label)

            # Query集
            for idx in query_indices:
                query_data['video'].append(self.data['video'][idx])
                query_data['imu'].append(self.data['imu'][idx])
                query_data['audio'].append(self.data['audio'][idx])
                query_labels.append(new_label)

        # 转换为tensor
        support_data = {k: torch.stack(v) for k, v in support_data.items()}
        query_data = {k: torch.stack(v) for k, v in query_data.items()}
        support_labels = torch.tensor(support_labels)
        query_labels = torch.tensor(query_labels)

        return support_data, support_labels, query_data, query_labels

    def __call__(self) -> List[Tuple]:
        """采样一批任务"""
        return [self.sample_task() for _ in range(self.n_tasks)]


def evaluate_few_shot(
    model: nn.Module,
    task_sampler: FewShotTaskSampler,
    n_test_tasks: int,
    device: torch.device,
    method: str = 'prototypical'
) -> Dict[str, float]:
    """评估few-shot性能"""
    model.eval()

    total_accuracy = 0.0
    total_loss = 0.0

    with torch.no_grad():
        for _ in tqdm(range(n_test_tasks), desc='Evaluating'):
            support_data, support_labels, query_data, query_labels = task_sampler.sample_task()

            # 移动到设备
            support_data = {k: v.to(device) for k, v in support_data.items()}
            support_labels = support_labels.to(device)
            query_data = {k: v.to(device) for k, v in query_data.items()}
            query_labels = query_labels.to(device)

            if method == 'prototypical':
                outputs = model(support_data, support_labels, query_data, query_labels)
            else:
                # 快速适应方法
                adapted_model = model.adapt(support_data, support_labels)
                outputs = adapted_model(query_data)
                predictions = torch.argmax(outputs['logits'], dim=1)
                accuracy = (predictions == query_labels).float().mean()
                loss = nn.functional.cross_entropy(outputs['logits'], query_labels)

                outputs = {'accuracy': accuracy, 'loss': loss}

            total_accuracy += outputs['accuracy'].item()
            total_loss += outputs['loss'].item()

    return {
        'accuracy': total_accuracy / n_test_tasks,
        'loss': total_loss / n_test_tasks
    }


def main():
    parser = argparse.ArgumentParser(description='Few-Shot Fine-tuning')
    parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    parser.add_argument('--pretrained_model', type=str, required=True, help='预训练模型路径')
    parser.add_argument('--output_dir', type=str, default='./fewshot_models', help='输出目录')
    parser.add_argument('--method', type=str, default='prototypical',
                        choices=['prototypical', 'maml', 'reptile', 'fast_adapt'],
                        help='Few-shot方法')
    parser.add_argument('--n_way', type=int, default=5, help='N-way分类')
    parser.add_argument('--n_support', type=int, default=5, help='每类支持样本数')
    parser.add_argument('--n_query', type=int, default=15, help='每类查询样本数')
    parser.add_argument('--n_train_tasks', type=int, default=1000, help='训练任务数')
    parser.add_argument('--n_test_tasks', type=int, default=100, help='测试任务数')
    parser.add_argument('--inner_lr', type=float, default=0.01, help='内循环学习率')
    parser.add_argument('--outer_lr', type=float, default=0.001, help='外循环学习率')
    parser.add_argument('--device', type=str, default='cuda', help='设备')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载预训练编码器
    print(f"Loading pretrained model from {args.pretrained_model}")
    checkpoint = torch.load(args.pretrained_model, map_location=device)

    encoder = MultiModalEncoder(
        video_dim=2048,
        imu_dim=3,
        audio_dim=512,
        hidden_dim=1024,
        output_dim=512
    )

    # 加载编码器权重
    if 'encoder' in checkpoint['model_state_dict']:
        encoder.load_state_dict(checkpoint['model_state_dict']['encoder'])
    else:
        # 尝试加载完整模型的编码器部分
        encoder_state = {k.replace('encoder.', ''): v
                        for k, v in checkpoint['model_state_dict'].items()
                        if k.startswith('encoder.')}
        encoder.load_state_dict(encoder_state)

    encoder = encoder.to(device)

    # 创建few-shot模型
    if args.method == 'prototypical':
        model = PrototypicalNetwork(encoder, distance_metric='euclidean')
        model = model.to(device)

    elif args.method in ['maml', 'reptile']:
        # 创建完整模型（编码器+分类器）
        model = FastAdaptationModule(encoder, n_classes=args.n_way)
        model = model.to(device)

        # 创建元学习训练器
        trainer = MetaLearningTrainer(
            model,
            algorithm=args.method,
            inner_lr=args.inner_lr,
            outer_lr=args.outer_lr,
            n_inner_steps=5
        )

    elif args.method == 'fast_adapt':
        model = FastAdaptationModule(
            encoder,
            n_classes=args.n_way,
            adaptation_lr=args.inner_lr,
            n_adaptation_steps=10
        )
        model = model.to(device)

    # 创建任务采样器
    train_sampler = FewShotTaskSampler(
        args.data_dir,
        n_way=args.n_way,
        n_support=args.n_support,
        n_query=args.n_query,
        n_tasks=args.n_train_tasks
    )

    test_sampler = FewShotTaskSampler(
        args.data_dir,
        n_way=args.n_way,
        n_support=args.n_support,
        n_query=args.n_query,
        n_tasks=args.n_test_tasks
    )

    # 训练
    print(f"\nStarting {args.method} few-shot training...")
    print(f"{args.n_way}-way {args.n_support}-shot")
    print(f"Training tasks: {args.n_train_tasks}")

    if args.method == 'prototypical':
        # Prototypical Network训练
        optimizer = torch.optim.Adam(model.parameters(), lr=args.outer_lr)

        for task_idx in tqdm(range(args.n_train_tasks), desc='Training'):
            support_data, support_labels, query_data, query_labels = train_sampler.sample_task()

            # 移动到设备
            support_data = {k: v.to(device) for k, v in support_data.items()}
            support_labels = support_labels.to(device)
            query_data = {k: v.to(device) for k, v in query_data.items()}
            query_labels = query_labels.to(device)

            # 训练
            optimizer.zero_grad()
            outputs = model(support_data, support_labels, query_data, query_labels)
            loss = outputs['loss']
            loss.backward()
            optimizer.step()

            if (task_idx + 1) % 100 == 0:
                print(f"\nTask {task_idx + 1}: Loss = {loss.item():.4f}, Acc = {outputs['accuracy'].item():.4f}")

    elif args.method in ['maml', 'reptile']:
        # 元学习训练
        n_epochs = args.n_train_tasks // 100

        for epoch in range(n_epochs):
            metrics = trainer.train_epoch(train_sampler, n_tasks=100)
            print(f"\nEpoch {epoch + 1}/{n_epochs}")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")

    # 评估
    print("\nEvaluating on test tasks...")
    test_metrics = evaluate_few_shot(
        model,
        test_sampler,
        args.n_test_tasks,
        device,
        method=args.method
    )

    print(f"\nTest Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Loss: {test_metrics['loss']:.4f}")

    # 保存模型
    model_path = os.path.join(args.output_dir, f'{args.method}_{args.n_way}way_{args.n_support}shot.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'test_accuracy': test_metrics['accuracy'],
        'args': vars(args)
    }, model_path)
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()
