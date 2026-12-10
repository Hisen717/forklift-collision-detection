"""
实验评估主程序
用于运行完整的系统可行性验证和实验评估
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import argparse
import logging
from pathlib import Path
import sys

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent.parent))

from analysis.experiments import ExperimentRunner, MetricsCalculator
from analysis.taxonomy.collision_taxonomy import CollisionTaxonomy

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DummyModel(nn.Module):
    """示例模型（实际使用时替换为真实模型）"""

    def __init__(
        self,
        num_classes: int = 24,
        use_multimodal: bool = True,
        use_temporal: bool = True,
        use_contrastive: bool = True,
        use_dual_camera: bool = True,
        use_attention: bool = True
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_multimodal = use_multimodal
        self.use_temporal = use_temporal
        self.use_contrastive = use_contrastive
        self.use_dual_camera = use_dual_camera
        self.use_attention = use_attention

        # 简单的分类器
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # 简化处理：假设输入已经是特征向量
        if len(x.shape) == 4:  # [B, C, H, W]
            x = torch.mean(x, dim=[2, 3])  # 全局平均池化
            if x.shape[1] != 512:
                # 调整维度
                x = torch.nn.functional.adaptive_avg_pool1d(x.unsqueeze(1), 512).squeeze(1)

        return self.classifier(x)


class DummyDataset(Dataset):
    """示例数据集（实际使用时替换为真实数据集）"""

    def __init__(self, num_samples: int = 1000, num_classes: int = 24):
        self.num_samples = num_samples
        self.num_classes = num_classes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 生成随机数据
        input_data = torch.randn(3, 224, 224)
        label = torch.randint(0, self.num_classes, (1,)).item()

        return {
            'input': input_data,
            'label': label
        }


def main():
    parser = argparse.ArgumentParser(description='叉车碰撞检测系统实验评估')
    parser.add_argument('--model_path', type=str, default=None, help='模型权重路径')
    parser.add_argument('--data_dir', type=str, default='./datasets', help='数据集目录')
    parser.add_argument('--output_dir', type=str, default='./experiment_results', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--run_ablation', action='store_true', help='运行消融实验')
    parser.add_argument('--run_benchmark', action='store_true', help='运行性能基准测试')
    parser.add_argument('--generate_viz', action='store_true', help='生成可视化')

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("叉车碰撞检测系统 - 实验评估")
    logger.info("=" * 80)
    logger.info(f"设备: {args.device}")
    logger.info(f"输出目录: {args.output_dir}")

    # 获取类别名称
    taxonomy = CollisionTaxonomy()
    class_names = [subcat.name for subcat in taxonomy.SUBCATEGORIES.values()]
    num_classes = len(class_names)

    logger.info(f"类别数量: {num_classes}")

    # 创建数据集和数据加载器
    logger.info("加载数据集...")

    # TODO: 替换为实际数据集
    train_dataset = DummyDataset(num_samples=1000, num_classes=num_classes)
    val_dataset = DummyDataset(num_samples=200, num_classes=num_classes)
    test_dataset = DummyDataset(num_samples=500, num_classes=num_classes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    logger.info(f"训练集: {len(train_dataset)} 样本")
    logger.info(f"验证集: {len(val_dataset)} 样本")
    logger.info(f"测试集: {len(test_dataset)} 样本")

    # 创建模型
    logger.info("创建模型...")
    model = DummyModel(num_classes=num_classes)

    # 加载权重
    if args.model_path and Path(args.model_path).exists():
        logger.info(f"加载模型权重: {args.model_path}")
        model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    else:
        logger.warning("未提供模型权重，使用随机初始化的模型")

    # 创建实验运行器
    runner = ExperimentRunner(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_classes=num_classes,
        class_names=class_names,
        device=args.device,
        output_dir=args.output_dir
    )

    # 运行完整评估
    results = runner.run_full_evaluation(
        run_ablation=args.run_ablation,
        run_benchmark=args.run_benchmark,
        generate_visualizations=args.generate_viz
    )

    logger.info("\n" + "=" * 80)
    logger.info("评估完成！")
    logger.info(f"结果保存在: {runner.run_dir}")
    logger.info("=" * 80)

    # 打印关键指标
    if 'base_evaluation' in results:
        metrics = results['base_evaluation']
        logger.info("\n关键指标:")
        logger.info(f"  准确率: {metrics.accuracy:.4f}")
        logger.info(f"  F1分数: {metrics.f1_score:.4f}")
        logger.info(f"  推理时间: {metrics.avg_inference_time:.4f}s")
        logger.info(f"  内存使用: {metrics.avg_memory_usage:.2f} MB")


if __name__ == '__main__':
    main()
