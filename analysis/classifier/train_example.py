"""
示例训练脚本
演示如何训练碰撞原因分类器
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .hierarchical_classifier import HierarchicalCollisionClassifier
from .multi_label_classifier import MultiLabelCollisionClassifier
from .ensemble_classifier import EnsembleCollisionClassifier
from .losses import CombinedLoss
from .trainer import ClassifierTrainer
from .inference import CollisionClassifierInference
from .confusion_matrix import ConfusionMatrixAnalyzer
from ..taxonomy.collision_taxonomy import CollisionTaxonomy


class CollisionDataset(Dataset):
    """
    碰撞数据集（示例）
    实际使用时需要替换为真实数据
    """

    def __init__(self, num_samples: int = 1000, feature_dim: int = 512):
        self.num_samples = num_samples
        self.feature_dim = feature_dim

        # 生成模拟数据
        self.features = torch.randn(num_samples, feature_dim)

        # 生成模拟标签
        self.category_labels = torch.randint(0, 8, (num_samples,))
        self.subcategory_labels = torch.zeros(num_samples, 24)

        # 为每个样本随机分配1-3个子类别标签
        for i in range(num_samples):
            num_labels = np.random.randint(1, 4)
            label_indices = np.random.choice(24, num_labels, replace=False)
            self.subcategory_labels[i, label_indices] = 1.0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            'features': self.features[idx],
            'category': self.category_labels[idx],
            'subcategory': self.subcategory_labels[idx]
        }


def train_hierarchical_classifier():
    """训练层次化分类器"""
    print("=" * 60)
    print("训练层次化碰撞原因分类器")
    print("=" * 60)

    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 创建数据集
    train_dataset = CollisionDataset(num_samples=2000)
    val_dataset = CollisionDataset(num_samples=500)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 创建模型
    model = HierarchicalCollisionClassifier(
        input_dim=512,
        hidden_dim=256,
        num_categories=8,
        num_subcategories=24,
        dropout=0.3
    )

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 计算类别权重
    class_weights = torch.tensor([
        CollisionTaxonomy.get_subcategory(code).severity_weight
        for code in CollisionTaxonomy.SUBCATEGORIES.keys()
    ])

    # 创建损失函数
    criterion = CombinedLoss(
        use_focal=True,
        use_hierarchical=True,
        use_consistency=True,
        focal_gamma=2.0,
        focal_alpha=class_weights,
        category_weight=0.3,
        subcategory_weight=0.7,
        consistency_weight=0.1
    )

    # 创建优化器
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )

    # 创建训练器
    trainer = ClassifierTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        use_calibration=True
    )

    # 训练
    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        early_stopping_patience=10,
        save_dir='./checkpoints/hierarchical'
    )

    # 校准
    trainer.calibrate(val_loader)

    print("\n训练完成！")

    return model, trainer


def train_multi_label_classifier():
    """训练多标签分类器"""
    print("=" * 60)
    print("训练多标签碰撞原因分类器")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 创建数据集
    train_dataset = CollisionDataset(num_samples=2000)
    val_dataset = CollisionDataset(num_samples=500)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 创建模型
    model = MultiLabelCollisionClassifier(
        input_dim=512,
        hidden_dims=[512, 256, 128],
        num_classes=24,
        dropout=0.3,
        use_attention=True
    )

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 创建损失函数
    from classifier.losses import FocalLoss
    criterion = FocalLoss(alpha=model.class_weights, gamma=2.0)

    # 创建优化器
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )

    # 创建训练器
    trainer = ClassifierTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        use_calibration=False
    )

    # 训练
    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        early_stopping_patience=10,
        save_dir='./checkpoints/multi_label'
    )

    print("\n训练完成！")

    return model, trainer


def train_ensemble_classifier():
    """训练集成分类器"""
    print("=" * 60)
    print("训练集成碰撞原因分类器")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 创建多个基础模型
    models = []

    # 模型1: 层次化分类器
    model1 = HierarchicalCollisionClassifier(
        input_dim=512,
        hidden_dim=256,
        num_categories=8,
        num_subcategories=24
    )
    models.append(model1)

    # 模型2: 多标签分类器
    model2 = MultiLabelCollisionClassifier(
        input_dim=512,
        hidden_dims=[512, 256, 128],
        num_classes=24
    )
    models.append(model2)

    # 模型3: 另一个层次化分类器（不同配置）
    model3 = HierarchicalCollisionClassifier(
        input_dim=512,
        hidden_dim=128,
        num_categories=8,
        num_subcategories=24,
        dropout=0.5
    )
    models.append(model3)

    # 创建集成分类器
    ensemble = EnsembleCollisionClassifier(
        models=models,
        weights=[0.4, 0.35, 0.25],
        ensemble_method='weighted_average'
    )

    print(f"集成模型数量: {len(models)}")
    print(f"集成方法: weighted_average")

    return ensemble


def evaluate_classifier(model, val_loader, device='cuda'):
    """评估分类器"""
    print("\n" + "=" * 60)
    print("评估分类器性能")
    print("=" * 60)

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            targets = batch['subcategory']

            outputs = model(features)

            if 'global_subcat_probs' in outputs:
                probs = outputs['global_subcat_probs']
            elif 'probs' in outputs:
                probs = outputs['probs']
            else:
                continue

            # 转换为单标签（取最高概率）
            preds = torch.argmax(probs, dim=-1)
            targets_single = torch.argmax(targets, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets_single.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # 创建混淆矩阵分析器
    analyzer = ConfusionMatrixAnalyzer()

    # 计算混淆矩阵
    cm = analyzer.compute_confusion_matrix(all_targets, all_preds)
    cm_norm = analyzer.compute_confusion_matrix(all_targets, all_preds, normalize='true')

    # 分析错误
    error_analysis = analyzer.analyze_errors(all_targets, all_preds, top_k=10)

    print(f"\n总体准确率: {error_analysis['overall_accuracy']:.4f}")
    print(f"总错误数: {error_analysis['total_errors']}")

    print("\n前10个最常见错误:")
    for i, error in enumerate(error_analysis['top_errors'][:10], 1):
        print(f"  {i}. {error['true_class']} -> {error['predicted_class']}: {error['count']}次")

    # 生成分类报告
    print("\n分类报告:")
    report = analyzer.generate_classification_report(all_targets, all_preds)
    print(report)

    return analyzer, cm, cm_norm


def demo_inference():
    """演示推理"""
    print("\n" + "=" * 60)
    print("推理演示")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 创建模型
    model = HierarchicalCollisionClassifier(
        input_dim=512,
        hidden_dim=256,
        num_categories=8,
        num_subcategories=24
    )

    # 创建推理引擎
    inference_engine = CollisionClassifierInference(
        model=model,
        device=device
    )

    # 生成测试数据
    test_features = torch.randn(3, 512)

    # 预测
    results = inference_engine.predict(test_features, top_k=3)

    # 打印结果
    for i, result in enumerate(results):
        print(f"\n样本 {i + 1}:")
        print(inference_engine.explain_prediction(result))

        # 风险评估
        risk = inference_engine.get_risk_assessment(result)
        print(f"\n风险评估:")
        print(f"  风险分数: {risk['risk_score']:.4f}")
        print(f"  风险等级: {risk['risk_level']}")
        print(f"  建议措施: {', '.join(risk['recommended_actions'])}")


if __name__ == "__main__":
    # 训练层次化分类器
    model, trainer = train_hierarchical_classifier()

    # 评估
    val_dataset = CollisionDataset(num_samples=500)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    analyzer, cm, cm_norm = evaluate_classifier(model, val_loader)

    # 推理演示
    demo_inference()

    print("\n" + "=" * 60)
    print("所有任务完成！")
    print("=" * 60)
