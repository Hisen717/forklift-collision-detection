"""
快速适应模块
支持新碰撞类型的快速学习和适应
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict


class FastAdaptationModule(nn.Module):
    """
    快速适应模块
    支持1-shot到5-shot的快速学习
    """

    def __init__(
        self,
        encoder: nn.Module,
        n_classes: int,
        adaptation_lr: float = 0.01,
        n_adaptation_steps: int = 10,
        use_batch_norm_adaptation: bool = True
    ):
        """
        Args:
            encoder: 特征编码器
            n_classes: 类别数
            adaptation_lr: 适应学习率
            n_adaptation_steps: 适应步数
            use_batch_norm_adaptation: 是否适应BatchNorm层
        """
        super().__init__()
        self.encoder = encoder
        self.n_classes = n_classes
        self.adaptation_lr = adaptation_lr
        self.n_adaptation_steps = n_adaptation_steps
        self.use_batch_norm_adaptation = use_batch_norm_adaptation

        # 分类头
        encoder_dim = self._get_encoder_dim()
        self.classifier = nn.Linear(encoder_dim, n_classes)

        # 适应性权重生成器
        self.weight_generator = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim // 2),
            nn.ReLU(),
            nn.Linear(encoder_dim // 2, encoder_dim)
        )

    def _get_encoder_dim(self) -> int:
        if hasattr(self.encoder, 'output_dim'):
            return self.encoder.output_dim
        return 512

    def forward(
        self,
        data: Dict[str, torch.Tensor],
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """标准前向传播"""
        features = self.encoder(**data)
        logits = self.classifier(features)

        outputs = {'logits': logits}
        if return_features:
            outputs['features'] = features

        return outputs

    def adapt(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor,
        adaptation_method: str = 'fine_tune'
    ) -> 'FastAdaptationModule':
        """
        快速适应到新任务

        Args:
            support_data: 支持集数据
            support_labels: 支持集标签
            adaptation_method: 'fine_tune', 'prototype', 'weight_generation'

        Returns:
            adapted_module: 适应后的模块
        """
        if adaptation_method == 'fine_tune':
            return self._fine_tune_adaptation(support_data, support_labels)
        elif adaptation_method == 'prototype':
            return self._prototype_adaptation(support_data, support_labels)
        elif adaptation_method == 'weight_generation':
            return self._weight_generation_adaptation(support_data, support_labels)
        else:
            raise ValueError(f"Unknown adaptation method: {adaptation_method}")

    def _fine_tune_adaptation(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor
    ) -> 'FastAdaptationModule':
        """微调适应"""
        import copy
        adapted_module = copy.deepcopy(self)

        # 只微调分类头
        optimizer = torch.optim.SGD(
            adapted_module.classifier.parameters(),
            lr=self.adaptation_lr
        )

        adapted_module.train()
        for step in range(self.n_adaptation_steps):
            optimizer.zero_grad()
            outputs = adapted_module(support_data)
            loss = F.cross_entropy(outputs['logits'], support_labels)
            loss.backward()
            optimizer.step()

        adapted_module.eval()
        return adapted_module

    def _prototype_adaptation(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor
    ) -> 'FastAdaptationModule':
        """基于原型的适应"""
        import copy
        adapted_module = copy.deepcopy(self)

        with torch.no_grad():
            # 提取特征
            features = adapted_module.encoder(**support_data)

            # 计算每个类的原型
            unique_labels = torch.unique(support_labels)
            prototypes = []

            for label in unique_labels:
                mask = support_labels == label
                class_features = features[mask]
                prototype = class_features.mean(dim=0)
                prototypes.append(prototype)

            prototypes = torch.stack(prototypes)  # (n_classes, D)

            # 更新分类器权重为原型
            adapted_module.classifier.weight.data = prototypes
            adapted_module.classifier.bias.data.zero_()

        return adapted_module

    def _weight_generation_adaptation(
        self,
        support_data: Dict[str, torch.Tensor],
        support_labels: torch.Tensor
    ) -> 'FastAdaptationModule':
        """基于权重生成的适应"""
        import copy
        adapted_module = copy.deepcopy(self)

        with torch.no_grad():
            # 提取特征
            features = adapted_module.encoder(**support_data)

            # 为每个类生成权重
            unique_labels = torch.unique(support_labels)
            new_weights = []

            for label in unique_labels:
                mask = support_labels == label
                class_features = features[mask]
                class_prototype = class_features.mean(dim=0)

                # 生成适应性权重
                adapted_weight = adapted_module.weight_generator(class_prototype)
                new_weights.append(adapted_weight)

            new_weights = torch.stack(new_weights)

            # 更新分类器
            adapted_module.classifier.weight.data = new_weights

        return adapted_module

    def incremental_learning(
        self,
        new_class_data: Dict[str, torch.Tensor],
        new_class_labels: torch.Tensor,
        old_class_data: Optional[Dict[str, torch.Tensor]] = None,
        old_class_labels: Optional[torch.Tensor] = None
    ):
        """
        增量学习：添加新类别而不忘记旧类别

        Args:
            new_class_data: 新类别数据
            new_class_labels: 新类别标签
            old_class_data: 旧类别数据（用于防止遗忘）
            old_class_labels: 旧类别标签
        """
        # 扩展分类器
        old_n_classes = self.classifier.out_features
        new_n_classes = torch.unique(new_class_labels).size(0)
        total_classes = old_n_classes + new_n_classes

        # 创建新的分类器
        encoder_dim = self.classifier.in_features
        new_classifier = nn.Linear(encoder_dim, total_classes)

        # 复制旧权重
        with torch.no_grad():
            new_classifier.weight.data[:old_n_classes] = self.classifier.weight.data
            new_classifier.bias.data[:old_n_classes] = self.classifier.bias.data

        self.classifier = new_classifier
        self.n_classes = total_classes

        # 训练新类别
        optimizer = torch.optim.Adam(self.classifier.parameters(), lr=self.adaptation_lr)

        for step in range(self.n_adaptation_steps):
            optimizer.zero_grad()

            # 新类别损失
            outputs = self(new_class_data)
            new_loss = F.cross_entropy(
                outputs['logits'][:, old_n_classes:],
                new_class_labels - old_n_classes
            )

            total_loss = new_loss

            # 旧类别损失（防止遗忘）
            if old_class_data is not None:
                old_outputs = self(old_class_data)
                old_loss = F.cross_entropy(
                    old_outputs['logits'][:, :old_n_classes],
                    old_class_labels
                )
                total_loss = total_loss + old_loss

            total_loss.backward()
            optimizer.step()


class EpisodicMemory:
    """情节记忆：存储少量代表性样本"""

    def __init__(
        self,
        memory_size_per_class: int = 5,
        selection_strategy: str = 'random'
    ):
        """
        Args:
            memory_size_per_class: 每个类别存储的样本数
            selection_strategy: 'random', 'herding', 'diversity'
        """
        self.memory_size_per_class = memory_size_per_class
        self.selection_strategy = selection_strategy
        self.memory = defaultdict(list)

    def add_samples(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        data: Optional[Dict[str, torch.Tensor]] = None
    ):
        """添加样本到记忆"""
        unique_labels = torch.unique(labels)

        for label in unique_labels:
            label_item = label.item()
            mask = labels == label
            class_features = features[mask]

            if self.selection_strategy == 'random':
                indices = torch.randperm(class_features.size(0))[:self.memory_size_per_class]
                selected_features = class_features[indices]

            elif self.selection_strategy == 'herding':
                # 选择最接近类中心的样本
                class_mean = class_features.mean(dim=0, keepdim=True)
                distances = torch.cdist(class_features, class_mean).squeeze()
                _, indices = torch.topk(distances, self.memory_size_per_class, largest=False)
                selected_features = class_features[indices]

            elif self.selection_strategy == 'diversity':
                # 选择多样性最大的样本
                selected_features = self._select_diverse_samples(
                    class_features,
                    self.memory_size_per_class
                )

            # 存储
            for feat in selected_features:
                self.memory[label_item].append(feat.detach().cpu())

            # 限制记忆大小
            if len(self.memory[label_item]) > self.memory_size_per_class:
                self.memory[label_item] = self.memory[label_item][-self.memory_size_per_class:]

    def _select_diverse_samples(
        self,
        features: torch.Tensor,
        n_samples: int
    ) -> torch.Tensor:
        """选择多样性最大的样本"""
        if features.size(0) <= n_samples:
            return features

        selected_indices = []
        remaining_indices = list(range(features.size(0)))

        # 首先选择随机样本
        first_idx = np.random.choice(remaining_indices)
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)

        # 迭代选择与已选样本距离最大的样本
        for _ in range(n_samples - 1):
            selected_features = features[selected_indices]
            remaining_features = features[remaining_indices]

            # 计算到已选样本的最小距离
            distances = torch.cdist(remaining_features, selected_features)
            min_distances = distances.min(dim=1)[0]

            # 选择距离最大的样本
            max_dist_idx = min_distances.argmax().item()
            selected_indices.append(remaining_indices[max_dist_idx])
            remaining_indices.pop(max_dist_idx)

        return features[selected_indices]

    def get_memory_samples(
        self,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取记忆中的所有样本"""
        all_features = []
        all_labels = []

        for label, features in self.memory.items():
            for feat in features:
                all_features.append(feat)
                all_labels.append(label)

        if len(all_features) == 0:
            return None, None

        features_tensor = torch.stack(all_features).to(device)
        labels_tensor = torch.tensor(all_labels, device=device)

        return features_tensor, labels_tensor

    def clear(self):
        """清空记忆"""
        self.memory.clear()


class AdaptiveThreshold:
    """自适应阈值：根据支持集动态调整分类阈值"""

    def __init__(self, initial_threshold: float = 0.5):
        self.threshold = initial_threshold
        self.class_thresholds = {}

    def calibrate(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        model: nn.Module,
        percentile: float = 90
    ):
        """
        根据支持集校准阈值

        Args:
            percentile: 使用第几百分位数作为阈值
        """
        with torch.no_grad():
            # 计算支持集的预测置信度
            logits = model.classifier(support_features)
            probs = F.softmax(logits, dim=1)

            unique_labels = torch.unique(support_labels)

            for label in unique_labels:
                mask = support_labels == label
                class_probs = probs[mask, label]

                # 使用百分位数作为阈值
                threshold = torch.quantile(class_probs, percentile / 100.0)
                self.class_thresholds[label.item()] = threshold.item()

    def predict_with_threshold(
        self,
        logits: torch.Tensor,
        return_confidence: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        使用自适应阈值进行预测

        Returns:
            predictions: 预测标签（低于阈值的标记为-1，表示未知）
            confidence: 预测置信度
        """
        probs = F.softmax(logits, dim=1)
        max_probs, predictions = torch.max(probs, dim=1)

        # 应用阈值
        for i, pred in enumerate(predictions):
            pred_label = pred.item()
            if pred_label in self.class_thresholds:
                if max_probs[i] < self.class_thresholds[pred_label]:
                    predictions[i] = -1  # 未知类别

        outputs = {'predictions': predictions}

        if return_confidence:
            outputs['confidence'] = max_probs

        return outputs


if __name__ == "__main__":
    print("Testing Fast Adaptation Module...")

    # 创建简单编码器
    class SimpleEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.output_dim = 128
            self.net = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 128)
            )

        def forward(self, x):
            return self.net(x)

    encoder = SimpleEncoder()

    # 测试快速适应模块
    print("\nTesting Fast Adaptation...")
    fast_adapt = FastAdaptationModule(encoder, n_classes=5, n_adaptation_steps=10)

    # 模拟支持集
    support_data = {'x': torch.randn(25, 512)}
    support_labels = torch.randint(0, 5, (25,))

    # 测试不同的适应方法
    for method in ['fine_tune', 'prototype', 'weight_generation']:
        print(f"\nTesting {method} adaptation...")
        adapted_module = fast_adapt.adapt(support_data, support_labels, adaptation_method=method)

        # 测试查询
        query_data = {'x': torch.randn(10, 512)}
        outputs = adapted_module(query_data)
        print(f"Output shape: {outputs['logits'].shape}")

    # 测试情节记忆
    print("\nTesting Episodic Memory...")
    memory = EpisodicMemory(memory_size_per_class=5, selection_strategy='diversity')

    features = torch.randn(50, 128)
    labels = torch.randint(0, 5, (50,))
    memory.add_samples(features, labels)

    mem_features, mem_labels = memory.get_memory_samples(torch.device('cpu'))
    print(f"Memory features shape: {mem_features.shape}")
    print(f"Memory labels shape: {mem_labels.shape}")

    # 测试自适应阈值
    print("\nTesting Adaptive Threshold...")
    threshold = AdaptiveThreshold()

    support_features = torch.randn(25, 128)
    support_labels = torch.randint(0, 5, (25,))
    threshold.calibrate(support_features, support_labels, fast_adapt)

    query_logits = torch.randn(10, 5)
    outputs = threshold.predict_with_threshold(query_logits, return_confidence=True)
    print(f"Predictions: {outputs['predictions']}")
    print(f"Confidence: {outputs['confidence']}")

    # 测试增量学习
    print("\nTesting Incremental Learning...")
    new_class_data = {'x': torch.randn(15, 512)}
    new_class_labels = torch.randint(5, 7, (15,))  # 新类别5和6

    fast_adapt.incremental_learning(new_class_data, new_class_labels)
    print(f"Updated classifier output features: {fast_adapt.classifier.out_features}")

    print("\nAll tests passed!")
