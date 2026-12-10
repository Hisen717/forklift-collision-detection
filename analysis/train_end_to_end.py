"""
端到端训练和测试主脚本
整合所有模块，完成完整的训练和验证流程
"""

import os
import sys
import json
import torch
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from analysis.data import (
    VideoParser,
    DatasetSplitter,
    DataStatistics,
    create_dataloaders
)
from analysis.detection import DetectionPipeline
from analysis.dual_camera import DualCameraFusionNetwork, DualCameraTrainer
from analysis.temporal import TemporalCausalModel, TemporalCausalTrainer
from analysis.classifier import HierarchicalCollisionClassifier, ClassifierTrainer
from analysis.fusion import create_system, SystemConfig
from analysis.explainability import create_explainability_api
from analysis.inference import OptimizedInferenceEngine


class EndToEndTrainer:
    """端到端训练器"""

    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 创建子目录
        self.checkpoints_dir = self.output_dir / 'checkpoints'
        self.logs_dir = self.output_dir / 'logs'
        self.reports_dir = self.output_dir / 'reports'

        for dir_path in [self.checkpoints_dir, self.logs_dir, self.reports_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        print(f"🚀 初始化端到端训练器")
        print(f"📁 输出目录: {self.output_dir}")
        print(f"💻 设备: {self.device}")

    def step1_prepare_data(self):
        """步骤1: 准备数据"""
        print("\n" + "="*80)
        print("📊 步骤1: 数据准备")
        print("="*80)

        # 解析视频
        print("\n1.1 解析视频文件...")
        parser = VideoParser(
            collision_video_dir=self.config['collision_video_dir'],
            normal_video_dir=self.config['normal_video_dir']
        )
        video_infos = parser.scan_all_videos()
        print(f"✅ 找到 {len(video_infos)} 个视频文件")

        # 生成统计报告
        print("\n1.2 生成数据统计报告...")
        stats = DataStatistics(video_infos)
        stats_dir = self.output_dir / 'data_statistics'
        report = stats.generate_report(str(stats_dir))
        print(f"✅ 统计报告已保存到: {stats_dir}")

        # 划分数据集
        print("\n1.3 划分训练/验证/测试集...")
        splitter = DatasetSplitter(
            train_ratio=self.config['train_ratio'],
            val_ratio=self.config['val_ratio'],
            test_ratio=self.config['test_ratio'],
            random_seed=self.config['random_seed']
        )
        train_set, val_set, test_set = splitter.split(video_infos)

        # 保存划分结果
        splits_dir = self.output_dir / 'splits'
        splitter.save_splits(train_set, val_set, test_set, str(splits_dir))

        print(f"✅ 训练集: {len(train_set)} 个视频")
        print(f"✅ 验证集: {len(val_set)} 个视频")
        print(f"✅ 测试集: {len(test_set)} 个视频")

        # 创建数据加载器
        print("\n1.4 创建数据加载器...")
        train_loader, val_loader, test_loader = create_dataloaders(
            train_set=train_set,
            val_set=val_set,
            test_set=test_set,
            batch_size=self.config['batch_size'],
            num_workers=self.config['num_workers'],
            num_frames=self.config['num_frames'],
            target_size=tuple(self.config['target_size']),
            cache_videos=self.config['cache_videos']
        )

        print(f"✅ 训练批次: {len(train_loader)}")
        print(f"✅ 验证批次: {len(val_loader)}")
        print(f"✅ 测试批次: {len(test_loader)}")

        return train_loader, val_loader, test_loader, train_set, val_set, test_set

    def step2_train_yolo_detection(self):
        """步骤2: YOLO检测（已训练好，直接加载）"""
        print("\n" + "="*80)
        print("🎯 步骤2: YOLO目标检测")
        print("="*80)

        yolo_model_path = self.config['yolo_model_path']
        if not Path(yolo_model_path).exists():
            print(f"❌ YOLO模型不存在: {yolo_model_path}")
            print("请先训练YOLO模型或提供正确的模型路径")
            return None

        print(f"\n✅ 加载训练好的YOLOv8m模型: {yolo_model_path}")
        yolo_pipeline = DetectionPipeline(model_path=yolo_model_path)

        # 测试检测
        print("\n测试YOLO检测...")
        # TODO: 在测试视频上运行检测

        return yolo_pipeline

    def step3_train_dual_camera_fusion(self, train_loader, val_loader):
        """步骤3: 训练双摄像头融合网络"""
        print("\n" + "="*80)
        print("📹 步骤3: 双摄像头时空融合网络训练")
        print("="*80)

        print("\n3.1 创建双摄像头融合模型...")
        model = DualCameraFusionNetwork(
            num_classes=self.config['num_classes'],
            use_attention=True,
            use_weighting=True
        ).to(self.device)

        print(f"✅ 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        print("\n3.2 开始训练...")
        trainer = DualCameraTrainer(
            model=model,
            device=self.device,
            learning_rate=self.config['learning_rate']
        )

        save_dir = self.checkpoints_dir / 'dual_camera'
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=self.config['dual_camera_epochs'],
            save_dir=str(save_dir)
        )

        print(f"\n✅ 双摄像头融合网络训练完成")
        print(f"📁 模型保存在: {save_dir}")

        return model, history

    def step4_train_temporal_reasoning(self, train_loader, val_loader):
        """步骤4: 训练时序因果推理模型"""
        print("\n" + "="*80)
        print("⏱️ 步骤4: 时序因果推理模型训练")
        print("="*80)

        print("\n4.1 创建时序因果推理模型...")
        model = TemporalCausalModel(
            input_dim=self.config['temporal_input_dim'],
            hidden_dim=self.config['temporal_hidden_dim'],
            num_layers=self.config['temporal_num_layers'],
            num_causal_factors=self.config['num_causal_factors']
        ).to(self.device)

        print(f"✅ 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        print("\n4.2 开始训练...")
        trainer = TemporalCausalTrainer(
            model=model,
            learning_rate=self.config['learning_rate']
        )

        save_dir = self.checkpoints_dir / 'temporal_causal'
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=self.config['temporal_epochs'],
            save_dir=str(save_dir)
        )

        print(f"\n✅ 时序因果推理模型训练完成")
        print(f"📁 模型保存在: {save_dir}")

        return model, history

    def step5_train_classifier(self, train_loader, val_loader):
        """步骤5: 训练碰撞原因分类器"""
        print("\n" + "="*80)
        print("🏷️ 步骤5: 碰撞原因分类器训练")
        print("="*80)

        print("\n5.1 创建层次化分类器...")
        model = HierarchicalCollisionClassifier(
            input_dim=self.config['classifier_input_dim'],
            hidden_dim=self.config['classifier_hidden_dim'],
            num_categories=8,  # 8大类
            num_subcategories=24  # 24子类
        ).to(self.device)

        print(f"✅ 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        print("\n5.2 开始训练...")
        trainer = ClassifierTrainer(
            model=model,
            device=self.device,
            learning_rate=self.config['learning_rate']
        )

        save_dir = self.checkpoints_dir / 'classifier'
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=self.config['classifier_epochs'],
            save_dir=str(save_dir)
        )

        print(f"\n✅ 碰撞原因分类器训练完成")
        print(f"📁 模型保存在: {save_dir}")

        return model, history

    def step6_train_multimodal_fusion(self, train_loader, val_loader):
        """步骤6: 训练多模态融合网络"""
        print("\n" + "="*80)
        print("🔗 步骤6: 多模态融合网络训练")
        print("="*80)

        print("\n6.1 创建多模态融合系统...")
        config = SystemConfig(
            d_model=self.config['fusion_d_model'],
            num_heads=self.config['fusion_num_heads'],
            num_fusion_layers=self.config['fusion_num_layers'],
            video_fps=30,
            sensor_fps=100,
            num_classes=self.config['num_classes']
        )

        system = create_system(config).to(self.device)
        print(f"✅ 模型参数量: {sum(p.numel() for p in system.parameters()):,}")

        print("\n6.2 开始训练...")
        # TODO: 实现多模态融合训练器
        print("⚠️ 多模态融合训练器待实现（需要多模态数据）")

        return system, {}

    def step7_evaluate_system(self, test_loader, models: Dict):
        """步骤7: 系统评估"""
        print("\n" + "="*80)
        print("📊 步骤7: 系统性能评估")
        print("="*80)

        print("\n7.1 评估各个模块...")
        results = {}

        # TODO: 实现完整的评估流程
        print("⚠️ 完整评估流程待实现")

        # 保存评估结果
        results_file = self.reports_dir / 'evaluation_results.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n✅ 评估结果已保存到: {results_file}")

        return results

    def step8_generate_report(self, results: Dict):
        """步骤8: 生成完整报告"""
        print("\n" + "="*80)
        print("📝 步骤8: 生成训练报告")
        print("="*80)

        report = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'results': results,
            'device': str(self.device),
            'pytorch_version': torch.__version__
        }

        report_file = self.reports_dir / 'training_report.json'
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\n✅ 训练报告已保存到: {report_file}")

        # 生成Markdown报告
        self._generate_markdown_report(report)

        return report

    def _generate_markdown_report(self, report: Dict):
        """生成Markdown格式的报告"""
        md_content = f"""# 端到端训练报告

## 训练信息

- **训练时间**: {report['timestamp']}
- **设备**: {report['device']}
- **PyTorch版本**: {report['pytorch_version']}

## 配置参数

```json
{json.dumps(report['config'], indent=2, ensure_ascii=False)}
```

## 训练结果

### 数据统计
- 训练集: {report['config']['train_ratio']*100}%
- 验证集: {report['config']['val_ratio']*100}%
- 测试集: {report['config']['test_ratio']*100}%

### 模型性能
（待补充）

## 下一步

1. 在测试集上进行完整评估
2. 进行消融实验
3. 优化推理性能
4. 部署到生产环境
"""

        md_file = self.reports_dir / 'training_report.md'
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write(md_content)

        print(f"✅ Markdown报告已保存到: {md_file}")

    def run(self):
        """运行完整的训练流程"""
        print("\n" + "="*80)
        print("🎯 开始端到端训练和测试")
        print("="*80)

        try:
            # 步骤1: 准备数据
            train_loader, val_loader, test_loader, train_set, val_set, test_set = \
                self.step1_prepare_data()

            # 步骤2: YOLO检测（已训练好）
            yolo_pipeline = self.step2_train_yolo_detection()

            # 步骤3: 训练双摄像头融合网络
            dual_camera_model, dual_camera_history = \
                self.step3_train_dual_camera_fusion(train_loader, val_loader)

            # 步骤4: 训练时序因果推理模型
            temporal_model, temporal_history = \
                self.step4_train_temporal_reasoning(train_loader, val_loader)

            # 步骤5: 训练碰撞原因分类器
            classifier_model, classifier_history = \
                self.step5_train_classifier(train_loader, val_loader)

            # 步骤6: 训练多模态融合网络
            fusion_system, fusion_history = \
                self.step6_train_multimodal_fusion(train_loader, val_loader)

            # 收集所有模型
            models = {
                'yolo': yolo_pipeline,
                'dual_camera': dual_camera_model,
                'temporal': temporal_model,
                'classifier': classifier_model,
                'fusion': fusion_system
            }

            # 步骤7: 系统评估
            results = self.step7_evaluate_system(test_loader, models)

            # 步骤8: 生成报告
            report = self.step8_generate_report(results)

            print("\n" + "="*80)
            print("🎉 端到端训练完成！")
            print("="*80)
            print(f"\n📁 所有结果保存在: {self.output_dir}")
            print(f"📊 查看报告: {self.reports_dir / 'training_report.md'}")

            return report

        except Exception as e:
            print(f"\n❌ 训练过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    parser = argparse.ArgumentParser(description='端到端训练和测试')
    parser.add_argument('--config', type=str, default='config/train_config.json',
                        help='配置文件路径')
    args = parser.parse_args()

    # 默认配置
    default_config = {
        # 数据路径
        'collision_video_dir': 'collision_videos/视频',
        'normal_video_dir': 'normal_videos',
        'yolo_model_path': 'datasets/train2/weights/best.pt',

        # 输出路径
        'output_dir': 'outputs/end_to_end_training',

        # 数据划分
        'train_ratio': 0.7,
        'val_ratio': 0.2,
        'test_ratio': 0.1,
        'random_seed': 42,

        # 数据加载
        'batch_size': 8,
        'num_workers': 4,
        'num_frames': 16,
        'target_size': [224, 224],
        'cache_videos': False,

        # 模型参数
        'num_classes': 24,
        'temporal_input_dim': 128,
        'temporal_hidden_dim': 256,
        'temporal_num_layers': 2,
        'num_causal_factors': 10,
        'classifier_input_dim': 512,
        'classifier_hidden_dim': 256,
        'fusion_d_model': 256,
        'fusion_num_heads': 8,
        'fusion_num_layers': 3,

        # 训练参数
        'learning_rate': 1e-4,
        'dual_camera_epochs': 50,
        'temporal_epochs': 100,
        'classifier_epochs': 50,
        'fusion_epochs': 50,
    }

    # 加载配置文件（如果存在）
    if Path(args.config).exists():
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
        # 合并默认配置
        default_config.update(config)

    config = default_config

    # 创建训练器并运行
    trainer = EndToEndTrainer(config)
    report = trainer.run()

    if report:
        print("\n✅ 训练成功完成！")
    else:
        print("\n❌ 训练失败")
        sys.exit(1)


if __name__ == '__main__':
    main()
