"""
使用示例脚本
演示如何使用few-shot学习框架
"""

import torch
import torch.nn as nn
import numpy as np

# 导入框架组件
from .contrastive_learning import SimCLRFramework, MoCoV3Framework, MultiModalEncoder
from .prototypical_networks import PrototypicalNetwork, TransductivePrototypicalNetwork
from .meta_learning import MAMLOptimizer, ReptileOptimizer, MetaLearningTrainer
from .data_augmentation import MultiModalAugmentation
from fast_adaptation import FastAdaptationModule, EpisodicMemory, AdaptiveThreshold


def example_1_contrastive_pretraining():
    """示例1：对比学习预训练"""
    print("=" * 60)
    print("示例1：对比学习预训练")
    print("=" * 60)

    # 创建多模态编码器
    encoder = MultiModalEncoder(
        video_dim=2048,
        imu_dim=128,
        audio_dim=512,
        hidden_dim=1024,
        output_dim=512
    )

    # 创建SimCLR框架
    model = SimCLRFramework(
        encoder,
        projection_dim=128,
        temperature=0.07,
        use_temporal=True
    )

    # 创建数据增强
    augmentation = MultiModalAugmentation(modality_dropout_prob=0.3)

    # 模拟数据
    batch_size = 16
    video = torch.randn(batch_size, 2048)
    imu = torch.randn(batch_size, 100, 128)
    audio = torch.randn(batch_size, 512)

    # 创建对比学习样本对
    view1, view2 = augmentation.create_contrastive_pair(video, imu, audio)

    # 前向传播
    temporal_x1 = view1.pop('imu')
    temporal_x2 = view2.pop('imu')
    outputs = model(view1, view2, temporal_x1, temporal_x2)

    print(f"对比损失: {outputs['loss'].item():.4f}")
    print(f"时序损失: {outputs['temporal_loss'].item():.4f}")
    print(f"总损失: {outputs['total_loss'].item():.4f}")
    print()


def example_2_prototypical_network():
    """示例2：原型网络few-shot分类"""
    print("=" * 60)
    print("示例2：原型网络5-way 5-shot分类")
    print("=" * 60)

    # 创建编码器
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

    # 创建原型网络
    proto_net = PrototypicalNetwork(
        encoder,
        distance_metric='euclidean',
        temperature=1.0
    )

    # 模拟5-way 5-shot任务
    n_way = 5
    n_support = 5
    n_query = 15

    support_data = {'x': torch.randn(n_way * n_support, 512)}
    support_labels = torch.arange(n_way).repeat_interleave(n_support)
    query_data = {'x': torch.randn(n_query, 512)}
    query_labels = torch.randint(0, n_way, (n_query,))

    # 训练
    outputs = proto_net(support_data, support_labels, query_data, query_labels)

    print(f"损失: {outputs['loss'].item():.4f}")
    print(f"准确率: {outputs['accuracy'].item():.4f}")
    print(f"原型形状: {outputs['prototypes'].shape}")
    print()


def example_3_maml_meta_learning():
    """示例3：MAML元学习"""
    print("=" * 60)
    print("示例3：MAML元学习")
    print("=" * 60)

    # 创建模型
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 5)
            )

        def forward(self, x):
            return {'logits': self.fc(x)}

    model = SimpleModel()

    # 创建MAML优化器
    maml = MAMLOptimizer(
        model,
        inner_lr=0.01,
        outer_lr=0.001,
        n_inner_steps=5,
        first_order=False
    )

    # 模拟任务批次
    task_batch = []
    for _ in range(4):
        support_data = {'x': torch.randn(25, 512)}
        support_labels = torch.randint(0, 5, (25,))
        query_data = {'x': torch.randn(15, 512)}
        query_labels = torch.randint(0, 5, (15,))
        task_batch.append((support_data, support_labels, query_data, query_labels))

    # 元训练步骤
    metrics = maml.meta_train_step(task_batch)

    print(f"元损失: {metrics['meta_loss']:.4f}")
    print(f"元准确率: {metrics['meta_accuracy']:.4f}")
    print()


def example_4_fast_adaptation():
    """示例4：快速适应新碰撞类型"""
    print("=" * 60)
    print("示例4：快速适应新碰撞类型")
    print("=" * 60)

    # 创建编码器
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

    # 创建快速适应模块
    fast_adapt = FastAdaptationModule(
        encoder,
        n_classes=5,
        adaptation_lr=0.01,
        n_adaptation_steps=10
    )

    # 模拟新碰撞类型的少量样本
    print("收集新碰撞类型的5个样本...")
    new_collision_samples = {'x': torch.randn(5, 512)}
    new_collision_labels = torch.tensor([0, 0, 1, 1, 2])  # 3个新类别

    # 测试不同的适应方法
    for method in ['fine_tune', 'prototype', 'weight_generation']:
        print(f"\n使用 {method} 方法适应...")
        adapted_model = fast_adapt.adapt(
            new_collision_samples,
            new_collision_labels,
            adaptation_method=method
        )

        # 测试适应后的模型
        query_data = {'x': torch.randn(10, 512)}
        outputs = adapted_model(query_data)
        predictions = torch.argmax(outputs['logits'], dim=1)

        print(f"  预测结果: {predictions.tolist()}")

    print()


def example_5_incremental_learning():
    """示例5：增量学习新类别"""
    print("=" * 60)
    print("示例5：增量学习新类别")
    print("=" * 60)

    # 创建编码器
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

    # 创建快速适应模块（初始5个类别）
    fast_adapt = FastAdaptationModule(
        encoder,
        n_classes=5,
        adaptation_lr=0.01,
        n_adaptation_steps=10
    )

    print(f"初始类别数: {fast_adapt.n_classes}")

    # 添加新类别
    print("\n添加2个新类别...")
    new_class_data = {'x': torch.randn(20, 512)}
    new_class_labels = torch.randint(5, 7, (20,))  # 类别5和6

    # 旧类别数据（防止遗忘）
    old_class_data = {'x': torch.randn(25, 512)}
    old_class_labels = torch.randint(0, 5, (25,))

    fast_adapt.incremental_learning(
        new_class_data,
        new_class_labels,
        old_class_data,
        old_class_labels
    )

    print(f"更新后类别数: {fast_adapt.n_classes}")
    print()


def example_6_episodic_memory():
    """示例6：情节记忆"""
    print("=" * 60)
    print("示例6：情节记忆")
    print("=" * 60)

    # 创建情节记忆
    memory = EpisodicMemory(
        memory_size_per_class=5,
        selection_strategy='diversity'
    )

    # 添加样本
    print("添加样本到记忆...")
    features = torch.randn(100, 128)
    labels = torch.randint(0, 5, (100,))

    memory.add_samples(features, labels)

    # 获取记忆样本
    mem_features, mem_labels = memory.get_memory_samples(torch.device('cpu'))

    print(f"记忆中的样本数: {mem_features.shape[0]}")
    print(f"每个类别的样本数: {memory.memory_size_per_class}")

    # 统计每个类别的样本数
    for label in range(5):
        count = (mem_labels == label).sum().item()
        print(f"  类别 {label}: {count} 个样本")

    print()


def example_7_adaptive_threshold():
    """示例7：自适应阈值"""
    print("=" * 60)
    print("示例7：自适应阈值")
    print("=" * 60)

    # 创建编码器和模型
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
    fast_adapt = FastAdaptationModule(encoder, n_classes=5)

    # 创建自适应阈值
    threshold = AdaptiveThreshold(initial_threshold=0.5)

    # 在支持集上校准阈值
    print("在支持集上校准阈值...")
    support_features = torch.randn(25, 128)
    support_labels = torch.randint(0, 5, (25,))

    threshold.calibrate(support_features, support_labels, fast_adapt, percentile=90)

    print("每个类别的阈值:")
    for label, thresh in threshold.class_thresholds.items():
        print(f"  类别 {label}: {thresh:.4f}")

    # 使用阈值进行预测
    print("\n使用自适应阈值预测...")
    query_logits = torch.randn(10, 5)
    outputs = threshold.predict_with_threshold(query_logits, return_confidence=True)

    print(f"预测结果: {outputs['predictions'].tolist()}")
    print(f"置信度: {outputs['confidence'].tolist()}")
    print("注: -1 表示低于阈值的未知类别")
    print()


def example_8_complete_pipeline():
    """示例8：完整的few-shot学习流程"""
    print("=" * 60)
    print("示例8：完整的Few-Shot学习流程")
    print("=" * 60)

    # 步骤1：对比学习预训练
    print("\n步骤1：对比学习预训练")
    print("-" * 40)

    encoder = MultiModalEncoder(
        video_dim=2048,
        imu_dim=128,
        audio_dim=512,
        output_dim=512
    )

    simclr = SimCLRFramework(encoder, use_temporal=True)
    print("✓ 创建SimCLR模型")

    # 步骤2：Few-shot微调
    print("\n步骤2：Few-Shot微调")
    print("-" * 40)

    proto_net = PrototypicalNetwork(encoder)
    print("✓ 创建原型网络")

    # 步骤3：快速适应
    print("\n步骤3：快速适应新类别")
    print("-" * 40)

    fast_adapt = FastAdaptationModule(encoder, n_classes=5)

    support_data = {'x': torch.randn(5, 512)}
    support_labels = torch.tensor([0, 0, 1, 1, 2])

    adapted_model = fast_adapt.adapt(
        support_data,
        support_labels,
        adaptation_method='prototype'
    )
    print("✓ 模型已适应新类别")

    # 步骤4：推理
    print("\n步骤4：推理")
    print("-" * 40)

    query_data = {'x': torch.randn(10, 512)}
    outputs = adapted_model(query_data)
    predictions = torch.argmax(outputs['logits'], dim=1)

    print(f"✓ 预测完成: {predictions.tolist()}")
    print()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Few-Shot Learning Framework 使用示例")
    print("=" * 60 + "\n")

    # 运行所有示例
    example_1_contrastive_pretraining()
    example_2_prototypical_network()
    example_3_maml_meta_learning()
    example_4_fast_adaptation()
    example_5_incremental_learning()
    example_6_episodic_memory()
    example_7_adaptive_threshold()
    example_8_complete_pipeline()

    print("=" * 60)
    print("所有示例运行完成！")
    print("=" * 60)
