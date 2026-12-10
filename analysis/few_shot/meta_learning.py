"""
元学习优化器实现
支持MAML和Reptile算法
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Callable
from collections import OrderedDict
import copy


class MAMLOptimizer:
    """
    Model-Agnostic Meta-Learning (MAML)
    模型无关的元学习算法
    """

    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 0.01,
        outer_lr: float = 0.001,
        n_inner_steps: int = 5,
        first_order: bool = False
    ):
        """
        Args:
            model: 要训练的模型
            inner_lr: 内循环学习率（任务适应）
            outer_lr: 外循环学习率（元更新）
            n_inner_steps: 内循环步数
            first_order: 是否使用一阶近似（First-Order MAML）
        """
        self.model = model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.n_inner_steps = n_inner_steps
        self.first_order = first_order

        # 元优化器
        self.meta_optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=outer_lr
        )

    def inner_loop(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor,
        create_graph: bool = True
    ) -> OrderedDict:
        """
        内循环：在支持集上快速适应

        Args:
            support_data: 支持集数据
            support_labels: 支持集标签
            create_graph: 是否创建计算图（用于二阶导数）

        Returns:
            adapted_params: 适应后的参数
        """
        # 复制当前参数
        adapted_params = OrderedDict(
            (name, param.clone())
            for name, param in self.model.named_parameters()
        )

        # 内循环更新
        for step in range(self.n_inner_steps):
            # 前向传播（使用适应后的参数）
            outputs = self._forward_with_params(support_data, adapted_params)
            loss = F.cross_entropy(outputs['logits'], support_labels)

            # 计算梯度
            grads = torch.autograd.grad(
                loss,
                adapted_params.values(),
                create_graph=create_graph and not self.first_order
            )

            # 更新参数
            adapted_params = OrderedDict(
                (name, param - self.inner_lr * grad)
                for (name, param), grad in zip(adapted_params.items(), grads)
            )

        return adapted_params

    def _forward_with_params(
        self,
        data: Dict[str, torch.Tensor],
        params: OrderedDict
    ) -> Dict[str, torch.Tensor]:
        """使用指定参数进行前向传播"""
        # 临时替换模型参数
        original_params = OrderedDict(self.model.named_parameters())

        for name, param in params.items():
            # 找到对应的模块并替换参数
            module_path, param_name = name.rsplit('.', 1)
            module = self.model
            for attr in module_path.split('.'):
                module = getattr(module, attr)
            setattr(module, param_name, nn.Parameter(param))

        # 前向传播
        outputs = self.model(**data)

        # 恢复原始参数
        for name, param in original_params.items():
            module_path, param_name = name.rsplit('.', 1)
            module = self.model
            for attr in module_path.split('.'):
                module = getattr(module, attr)
            setattr(module, param_name, param)

        return outputs

    def meta_train_step(
        self,
        task_batch: List[Tuple[Dict, torch.Tensor, Dict, torch.Tensor]]
    ) -> Dict[str, float]:
        """
        元训练步骤

        Args:
            task_batch: [(support_data, support_labels, query_data, query_labels), ...]

        Returns:
            metrics: 训练指标
        """
        self.meta_optimizer.zero_grad()

        meta_loss = 0.0
        meta_accuracy = 0.0

        for support_data, support_labels, query_data, query_labels in task_batch:
            # 内循环：在支持集上适应
            adapted_params = self.inner_loop(
                support_data,
                support_labels,
                create_graph=not self.first_order
            )

            # 在查询集上评估
            outputs = self._forward_with_params(query_data, adapted_params)
            loss = F.cross_entropy(outputs['logits'], query_labels)

            meta_loss += loss

            # 计算准确率
            predictions = torch.argmax(outputs['logits'], dim=1)
            accuracy = (predictions == query_labels).float().mean()
            meta_accuracy += accuracy

        # 平均损失
        meta_loss = meta_loss / len(task_batch)
        meta_accuracy = meta_accuracy / len(task_batch)

        # 元更新
        meta_loss.backward()
        self.meta_optimizer.step()

        return {
            'meta_loss': meta_loss.item(),
            'meta_accuracy': meta_accuracy.item()
        }

    def adapt(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor
    ) -> nn.Module:
        """
        快速适应到新任务

        Returns:
            adapted_model: 适应后的模型
        """
        # 创建模型副本
        adapted_model = copy.deepcopy(self.model)

        # 在支持集上微调
        optimizer = torch.optim.SGD(
            adapted_model.parameters(),
            lr=self.inner_lr
        )

        for step in range(self.n_inner_steps):
            optimizer.zero_grad()
            outputs = adapted_model(**support_data)
            loss = F.cross_entropy(outputs['logits'], support_labels)
            loss.backward()
            optimizer.step()

        return adapted_model


class ReptileOptimizer:
    """
    Reptile元学习算法
    比MAML更简单，不需要二阶导数
    """

    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 0.01,
        outer_lr: float = 0.001,
        n_inner_steps: int = 5
    ):
        """
        Args:
            model: 要训练的模型
            inner_lr: 内循环学习率
            outer_lr: 外循环学习率（元学习率）
            n_inner_steps: 内循环步数
        """
        self.model = model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.n_inner_steps = n_inner_steps

    def inner_loop(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor
    ) -> OrderedDict:
        """
        内循环：在支持集上训练

        Returns:
            adapted_params: 适应后的参数
        """
        # 创建临时模型副本
        temp_model = copy.deepcopy(self.model)
        optimizer = torch.optim.SGD(
            temp_model.parameters(),
            lr=self.inner_lr
        )

        # 在支持集上训练
        for step in range(self.n_inner_steps):
            optimizer.zero_grad()
            outputs = temp_model(**support_data)
            loss = F.cross_entropy(outputs['logits'], support_labels)
            loss.backward()
            optimizer.step()

        # 返回适应后的参数
        return OrderedDict(temp_model.named_parameters())

    def meta_train_step(
        self,
        task_batch: List[Tuple[Dict, torch.Tensor]]
    ) -> Dict[str, float]:
        """
        元训练步骤

        Args:
            task_batch: [(support_data, support_labels), ...]

        Returns:
            metrics: 训练指标
        """
        # 保存初始参数
        initial_params = OrderedDict(
            (name, param.clone())
            for name, param in self.model.named_parameters()
        )

        # 收集所有任务的适应参数
        adapted_params_list = []

        for support_data, support_labels in task_batch:
            adapted_params = self.inner_loop(support_data, support_labels)
            adapted_params_list.append(adapted_params)

        # Reptile更新：朝着适应参数的平均方向移动
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                # 计算适应参数的平均值
                avg_adapted_param = torch.stack([
                    adapted_params[name].data
                    for adapted_params in adapted_params_list
                ]).mean(dim=0)

                # 更新参数
                param.data = param.data + self.outer_lr * (
                    avg_adapted_param - param.data
                )

        return {'meta_update': 'completed'}

    def adapt(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor
    ) -> nn.Module:
        """快速适应到新任务"""
        adapted_model = copy.deepcopy(self.model)
        optimizer = torch.optim.SGD(
            adapted_model.parameters(),
            lr=self.inner_lr
        )

        for step in range(self.n_inner_steps):
            optimizer.zero_grad()
            outputs = adapted_model(**support_data)
            loss = F.cross_entropy(outputs['logits'], support_labels)
            loss.backward()
            optimizer.step()

        return adapted_model


class MetaLearningTrainer:
    """元学习训练器，统一接口"""

    def __init__(
        self,
        model: nn.Module,
        algorithm: str = 'maml',
        inner_lr: float = 0.01,
        outer_lr: float = 0.001,
        n_inner_steps: int = 5,
        first_order: bool = False
    ):
        """
        Args:
            algorithm: 'maml' 或 'reptile'
        """
        self.model = model
        self.algorithm = algorithm

        if algorithm == 'maml':
            self.optimizer = MAMLOptimizer(
                model,
                inner_lr=inner_lr,
                outer_lr=outer_lr,
                n_inner_steps=n_inner_steps,
                first_order=first_order
            )
        elif algorithm == 'reptile':
            self.optimizer = ReptileOptimizer(
                model,
                inner_lr=inner_lr,
                outer_lr=outer_lr,
                n_inner_steps=n_inner_steps
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    def train_epoch(
        self,
        task_sampler: Callable,
        n_tasks: int
    ) -> Dict[str, float]:
        """
        训练一个epoch

        Args:
            task_sampler: 任务采样器函数
            n_tasks: 每个epoch的任务数

        Returns:
            metrics: 训练指标
        """
        total_metrics = {}

        for task_idx in range(n_tasks):
            # 采样任务
            task_batch = task_sampler()

            # 元训练步骤
            metrics = self.optimizer.meta_train_step(task_batch)

            # 累积指标
            for key, value in metrics.items():
                if key not in total_metrics:
                    total_metrics[key] = 0.0
                total_metrics[key] += value

        # 平均指标
        for key in total_metrics:
            total_metrics[key] /= n_tasks

        return total_metrics

    def evaluate(
        self,
        test_tasks: List[Tuple],
        n_adaptation_steps: Optional[int] = None
    ) -> Dict[str, float]:
        """
        在测试任务上评估

        Args:
            test_tasks: [(support_data, support_labels, query_data, query_labels), ...]
            n_adaptation_steps: 适应步数（如果为None，使用默认值）

        Returns:
            metrics: 评估指标
        """
        if n_adaptation_steps is not None:
            original_steps = self.optimizer.n_inner_steps
            self.optimizer.n_inner_steps = n_adaptation_steps

        total_accuracy = 0.0
        total_loss = 0.0

        with torch.no_grad():
            for support_data, support_labels, query_data, query_labels in test_tasks:
                # 适应
                adapted_model = self.optimizer.adapt(support_data, support_labels)

                # 评估
                outputs = adapted_model(**query_data)
                loss = F.cross_entropy(outputs['logits'], query_labels)
                predictions = torch.argmax(outputs['logits'], dim=1)
                accuracy = (predictions == query_labels).float().mean()

                total_loss += loss.item()
                total_accuracy += accuracy.item()

        if n_adaptation_steps is not None:
            self.optimizer.n_inner_steps = original_steps

        return {
            'test_loss': total_loss / len(test_tasks),
            'test_accuracy': total_accuracy / len(test_tasks)
        }


if __name__ == "__main__":
    print("Testing Meta-Learning Optimizers...")

    # 创建简单模型
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 5)  # 5-way分类
            )

        def forward(self, x):
            logits = self.fc(x)
            return {'logits': logits}

    model = SimpleModel()

    # 测试MAML
    print("\nTesting MAML...")
    maml = MAMLOptimizer(model, inner_lr=0.01, outer_lr=0.001, n_inner_steps=5)

    # 模拟任务批次
    task_batch = []
    for _ in range(4):
        support_data = {'x': torch.randn(25, 512)}
        support_labels = torch.randint(0, 5, (25,))
        query_data = {'x': torch.randn(15, 512)}
        query_labels = torch.randint(0, 5, (15,))
        task_batch.append((support_data, support_labels, query_data, query_labels))

    metrics = maml.meta_train_step(task_batch)
    print(f"MAML Meta Loss: {metrics['meta_loss']:.4f}")
    print(f"MAML Meta Accuracy: {metrics['meta_accuracy']:.4f}")

    # 测试Reptile
    print("\nTesting Reptile...")
    model2 = SimpleModel()
    reptile = ReptileOptimizer(model2, inner_lr=0.01, outer_lr=0.001, n_inner_steps=5)

    task_batch_reptile = [
        ({'x': torch.randn(25, 512)}, torch.randint(0, 5, (25,)))
        for _ in range(4)
    ]

    metrics = reptile.meta_train_step(task_batch_reptile)
    print(f"Reptile update completed")

    # 测试快速适应
    print("\nTesting Fast Adaptation...")
    support_data = {'x': torch.randn(5, 512)}
    support_labels = torch.tensor([0, 1, 2, 3, 4])
    adapted_model = maml.adapt(support_data, support_labels)
    print("Model adapted successfully")

    print("\nAll tests passed!")
