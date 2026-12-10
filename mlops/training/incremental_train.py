"""
增量训练 - 基于现有模型进行持续学习
"""
import os
import yaml
import argparse
from pathlib import Path
from datetime import datetime
import mlflow
from ultralytics import YOLO
import torch
from typing import Optional


class IncrementalTrainer:
    def __init__(self, base_model_path: str, config_path: str):
        self.base_model = YOLO(base_model_path)

        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.setup_mlflow()

    def setup_mlflow(self):
        """配置MLflow"""
        mlflow_config = self.config.get('mlflow', {})
        mlflow.set_tracking_uri(mlflow_config.get('tracking_uri', 'http://localhost:5000'))
        mlflow.set_experiment(mlflow_config.get('experiment_name', 'forklift_detection'))

    def incremental_train(self, new_data_path: str, freeze_layers: Optional[int] = None):
        """增量训练

        Args:
            new_data_path: 新数据集路径
            freeze_layers: 冻结前N层（None表示不冻结）
        """
        training_config = self.config['training']

        # 减少训练轮数（增量训练通常不需要太多轮）
        epochs = training_config.get('incremental_epochs', 20)

        with mlflow.start_run(run_name=f"incremental_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            mlflow.log_params({
                'training_type': 'incremental',
                'base_model': str(self.base_model.ckpt_path),
                'freeze_layers': freeze_layers,
                'epochs': epochs
            })

            # 冻结层
            if freeze_layers is not None:
                for i, (name, param) in enumerate(self.base_model.model.named_parameters()):
                    if i < freeze_layers:
                        param.requires_grad = False

            # 训练
            results = self.base_model.train(
                data=new_data_path,
                epochs=epochs,
                batch=training_config['batch_size'],
                imgsz=training_config['imgsz'],
                device=training_config['device'],
                lr0=training_config['lr0'] * 0.1,  # 使用较小的学习率
                project='runs/incremental',
                name=f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                exist_ok=True
            )

            # 记录指标
            metrics = results.results_dict
            mlflow.log_metrics({
                'mAP50': metrics.get('metrics/mAP50(B)', 0),
                'mAP50-95': metrics.get('metrics/mAP50-95(B)', 0),
                'precision': metrics.get('metrics/precision(B)', 0),
                'recall': metrics.get('metrics/recall(B)', 0)
            })

            # 保存模型
            best_model_path = Path(results.save_dir) / 'weights' / 'best.pt'
            mlflow.log_artifact(str(best_model_path))

            print(f"增量训练完成! 模型保存至: {best_model_path}")
            return results

    def active_learning_train(self, unlabeled_data_path: str,
                             uncertainty_threshold: float = 0.5,
                             max_samples: int = 1000):
        """主动学习训练

        选择模型不确定的样本进行标注和训练
        """
        from collections import defaultdict
        import numpy as np

        # 在未标注数据上进行推理
        results = self.base_model.predict(
            source=unlabeled_data_path,
            conf=0.1,  # 低置信度阈值以捕获不确定样本
            save=False
        )

        # 计算不确定性（使用置信度的熵）
        uncertain_samples = []
        for i, result in enumerate(results):
            if len(result.boxes) > 0:
                confidences = result.boxes.conf.cpu().numpy()
                # 计算熵作为不确定性度量
                entropy = -np.sum(confidences * np.log(confidences + 1e-10))

                if entropy > uncertainty_threshold:
                    uncertain_samples.append({
                        'index': i,
                        'path': result.path,
                        'uncertainty': entropy
                    })

        # 选择最不确定的样本
        uncertain_samples.sort(key=lambda x: x['uncertainty'], reverse=True)
        selected_samples = uncertain_samples[:max_samples]

        print(f"选择了 {len(selected_samples)} 个不确定样本进行标注")

        # 导出待标注样本列表
        output_file = Path('runs/active_learning') / f'uncertain_samples_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            for sample in selected_samples:
                f.write(f"{sample['path']}\t{sample['uncertainty']:.4f}\n")

        print(f"待标注样本列表已保存: {output_file}")
        return selected_samples


def main():
    parser = argparse.ArgumentParser(description="增量训练和主动学习")
    parser.add_argument("--base-model", required=True, help="基础模型路径")
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--mode", choices=["incremental", "active"],
                       default="incremental", help="训练模式")
    parser.add_argument("--data", required=True, help="数据路径")
    parser.add_argument("--freeze-layers", type=int, help="冻结前N层")
    parser.add_argument("--uncertainty-threshold", type=float, default=0.5,
                       help="主动学习不确定性阈值")
    parser.add_argument("--max-samples", type=int, default=1000,
                       help="主动学习最大样本数")

    args = parser.parse_args()

    trainer = IncrementalTrainer(args.base_model, args.config)

    if args.mode == "incremental":
        trainer.incremental_train(args.data, args.freeze_layers)
    elif args.mode == "active":
        trainer.active_learning_train(
            args.data,
            args.uncertainty_threshold,
            args.max_samples
        )


if __name__ == "__main__":
    main()
