#!/usr/bin/env python3
"""
模型部署更新脚本
将批量训练的最佳模型集成到现有系统中
"""

import shutil
import json
import yaml
from pathlib import Path
from datetime import datetime
import pandas as pd


class ModelDeployer:
    """模型部署器"""

    def __init__(self, experiments_dir: str = "experiments"):
        self.experiments_dir = Path(experiments_dir)
        self.project_root = Path(__file__).parent.parent
        self.vision_config = self.project_root / "vision" / "configs" / "model_config.yaml"

    def find_best_model(self, metric: str = "recall") -> dict:
        """
        找到最佳模型

        Args:
            metric: 评估指标 ('recall', 'mAP50_95', 'f1')

        Returns:
            最佳模型信息
        """
        results_file = self.experiments_dir / "experiment_results.json"

        if not results_file.exists():
            raise FileNotFoundError(f"结果文件不存在: {results_file}")

        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)

        # 过滤成功的实验
        successful = [r for r in results if r.get('status') == 'completed']

        if not successful:
            raise ValueError("没有成功完成的实验")

        # 根据指标排序
        if metric == 'f1':
            # 计算F1-score
            for r in successful:
                p, rec = r['precision'], r['recall']
                r['f1'] = 2 * (p * rec) / (p + rec) if (p + rec) > 0 else 0
            best = max(successful, key=lambda x: x['f1'])
        else:
            best = max(successful, key=lambda x: x.get(metric, 0))

        return best

    def deploy_model(self, model_info: dict, deployment_name: str = None):
        """
        部署模型到项目中

        Args:
            model_info: 模型信息
            deployment_name: 部署名称（默认使用实验ID）
        """
        if deployment_name is None:
            deployment_name = model_info['experiment_id']

        print(f"\n{'='*80}")
        print(f"部署模型: {deployment_name}")
        print(f"{'='*80}")

        # 1. 复制权重文件
        source_weight = Path(model_info['weights_path'])
        target_dir = self.project_root / "vision" / "models" / "weights"
        target_dir.mkdir(parents=True, exist_ok=True)

        target_weight = target_dir / f"{deployment_name}_best.pt"
        shutil.copy2(source_weight, target_weight)
        print(f"✅ 权重文件已复制: {target_weight}")

        # 2. 更新模型配置
        self.update_model_config(model_info, deployment_name, target_weight)

        # 3. 生成部署报告
        self.generate_deployment_report(model_info, deployment_name, target_weight)

        print(f"\n{'='*80}")
        print(f"✅ 模型部署完成！")
        print(f"{'='*80}")

    def update_model_config(self, model_info: dict, deployment_name: str, weight_path: Path):
        """更新模型配置文件"""
        if not self.vision_config.exists():
            print(f"⚠️  配置文件不存在，创建新配置: {self.vision_config}")
            config = {}
        else:
            with open(self.vision_config, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}

        # 添加新模型配置
        if 'models' not in config:
            config['models'] = {}

        config['models'][deployment_name] = {
            'weight_path': str(weight_path.relative_to(self.project_root)),
            'model_type': model_info['model'],
            'image_size': model_info['image_size'],
            'batch_size': model_info['batch_size'],
            'metrics': {
                'recall': float(model_info['recall']),
                'precision': float(model_info['precision']),
                'mAP50': float(model_info['mAP50']),
                'mAP50_95': float(model_info['mAP50_95']),
            },
            'deployment_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'description': model_info['description'],
        }

        # 设置为默认模型
        config['default_model'] = deployment_name

        # 保存配置
        self.vision_config.parent.mkdir(parents=True, exist_ok=True)
        with open(self.vision_config, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

        print(f"✅ 配置文件已更新: {self.vision_config}")

    def generate_deployment_report(self, model_info: dict, deployment_name: str, weight_path: Path):
        """生成部署报告"""
        report_file = self.project_root / "vision" / "models" / f"DEPLOYMENT_REPORT_{deployment_name}.md"

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(f"# 模型部署报告 - {deployment_name}\n\n")
            f.write(f"**部署时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("## 模型信息\n\n")
            f.write(f"- **实验ID**: {model_info['experiment_id']}\n")
            f.write(f"- **描述**: {model_info['description']}\n")
            f.write(f"- **模型类型**: {model_info['model']}\n")
            f.write(f"- **图像尺寸**: {model_info['image_size']}\n")
            f.write(f"- **批次大小**: {model_info['batch_size']}\n")
            f.write(f"- **优化器**: {model_info['optimizer']}\n\n")

            f.write("## 性能指标\n\n")
            f.write(f"| 指标 | 数值 | 相比基线 |\n")
            f.write(f"|------|------|----------|\n")
            f.write(f"| 召回率 | {model_info['recall']:.4f} | {(model_info['recall']-0.457)/0.457*100:+.1f}% |\n")
            f.write(f"| 精确率 | {model_info['precision']:.4f} | {(model_info['precision']-0.982)/0.982*100:+.1f}% |\n")
            f.write(f"| mAP@0.5 | {model_info['mAP50']:.4f} | {(model_info['mAP50']-0.527)/0.527*100:+.1f}% |\n")
            f.write(f"| mAP@0.5:0.95 | {model_info['mAP50_95']:.4f} | {(model_info['mAP50_95']-0.400)/0.400*100:+.1f}% |\n\n")

            f.write("## 训练信息\n\n")
            f.write(f"- **训练轮数**: {model_info['epochs_trained']}\n")
            f.write(f"- **训练时长**: {model_info['training_time_hours']:.2f} 小时\n")
            f.write(f"- **权重路径**: `{weight_path.relative_to(self.project_root)}`\n\n")

            f.write("## 使用方法\n\n")
            f.write("### Python API\n\n")
            f.write("```python\n")
            f.write("from ultralytics import YOLO\n\n")
            f.write(f"# 加载模型\n")
            f.write(f"model = YOLO('{weight_path.relative_to(self.project_root)}')\n\n")
            f.write(f"# 推理\n")
            f.write(f"results = model.predict('image.jpg', conf=0.25)\n")
            f.write("```\n\n")

            f.write("### 命令行\n\n")
            f.write("```bash\n")
            f.write(f"yolo detect predict \\\n")
            f.write(f"    model={weight_path.relative_to(self.project_root)} \\\n")
            f.write(f"    source=image.jpg \\\n")
            f.write(f"    conf=0.25\n")
            f.write("```\n\n")

            f.write("## 部署建议\n\n")
            f.write("### 推理参数\n\n")
            f.write(f"- **置信度阈值**: 0.25 (可根据实际场景调整)\n")
            f.write(f"- **IoU阈值**: 0.45 (NMS)\n")
            f.write(f"- **输入尺寸**: {model_info['image_size']}\n\n")

            f.write("### 性能优化\n\n")
            f.write("1. **TensorRT加速** (Jetson设备):\n")
            f.write("   ```bash\n")
            f.write(f"   yolo export model={weight_path.relative_to(self.project_root)} format=engine device=0\n")
            f.write("   ```\n\n")
            f.write("2. **ONNX导出** (通用部署):\n")
            f.write("   ```bash\n")
            f.write(f"   yolo export model={weight_path.relative_to(self.project_root)} format=onnx\n")
            f.write("   ```\n\n")

            f.write("## 注意事项\n\n")
            if model_info['recall'] < 0.55:
                f.write("⚠️  召回率仍低于55%，建议继续优化或收集更多数据\n\n")
            if model_info['precision'] < 0.90:
                f.write("⚠️  精确率低于90%，可能产生较多误报\n\n")

            f.write("---\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        print(f"✅ 部署报告已生成: {report_file}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='部署最佳模型到项目中')
    parser.add_argument('--experiments', type=str, default='experiments',
                       help='实验目录')
    parser.add_argument('--metric', type=str, default='recall',
                       choices=['recall', 'mAP50_95', 'f1'],
                       help='选择最佳模型的指标')
    parser.add_argument('--name', type=str, default=None,
                       help='部署名称（默认使用实验ID）')

    args = parser.parse_args()

    try:
        deployer = ModelDeployer(experiments_dir=args.experiments)

        # 找到最佳模型
        print(f"\n根据 {args.metric} 指标查找最佳模型...")
        best_model = deployer.find_best_model(metric=args.metric)

        print(f"\n找到最佳模型:")
        print(f"  实验ID: {best_model['experiment_id']}")
        print(f"  描述: {best_model['description']}")
        print(f"  召回率: {best_model['recall']:.4f}")
        print(f"  mAP50-95: {best_model['mAP50_95']:.4f}")

        # 确认部署
        confirm = input("\n是否部署此模型？(y/n): ")
        if confirm.lower() != 'y':
            print("取消部署")
            return

        # 部署模型
        deployer.deploy_model(best_model, deployment_name=args.name)

        print("\n下一步:")
        print("1. 在测试集上验证模型性能")
        print("2. 在真实场景中测试")
        print("3. 根据反馈调整置信度阈值")
        print("4. 考虑导出为TensorRT格式以加速推理")

    except Exception as e:
        print(f"\n❌ 部署失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
