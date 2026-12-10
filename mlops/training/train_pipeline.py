"""
训练Pipeline - 完整的模型训练流程
"""
import os
import yaml
import argparse
from pathlib import Path
from datetime import datetime
import mlflow
import mlflow.pytorch
from ultralytics import YOLO
import torch


class TrainingPipeline:
    def __init__(self, config_path: str):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.setup_mlflow()

    def setup_mlflow(self):
        """配置MLflow"""
        mlflow_config = self.config.get('mlflow', {})
        mlflow.set_tracking_uri(mlflow_config.get('tracking_uri', 'http://localhost:5000'))
        mlflow.set_experiment(mlflow_config.get('experiment_name', 'forklift_detection'))

    def prepare_dataset(self):
        """准备数据集"""
        data_config = self.config['data']
        dataset_path = Path(data_config['dataset_path'])

        # 创建数据集YAML
        dataset_yaml = {
            'path': str(dataset_path.absolute()),
            'train': data_config['train'],
            'val': data_config['val'],
            'test': data_config.get('test', 'images/test'),
            'nc': self.config['model']['nc'],
            'names': self.config['model']['names']
        }

        yaml_path = dataset_path / 'dataset.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(dataset_yaml, f, allow_unicode=True)

        return str(yaml_path)

    def train(self):
        """执行训练"""
        model_config = self.config['model']
        training_config = self.config['training']
        aug_config = self.config['augmentation']

        # 初始化模型
        model_name = model_config['name']
        if model_config.get('pretrained', True):
            model = YOLO(f"{model_name}.pt")
        else:
            model = YOLO(f"{model_name}.yaml")

        # 准备数据集
        dataset_yaml = self.prepare_dataset()

        # 开始MLflow运行
        with mlflow.start_run(run_name=self.config['mlflow'].get('run_name')):
            # 记录配置
            mlflow.log_params({
                'model': model_name,
                'epochs': training_config['epochs'],
                'batch_size': training_config['batch_size'],
                'imgsz': training_config['imgsz'],
                'optimizer': training_config['optimizer'],
                'lr0': training_config['lr0']
            })

            # 训练模型
            results = model.train(
                data=dataset_yaml,
                epochs=training_config['epochs'],
                batch=training_config['batch_size'],
                imgsz=training_config['imgsz'],
                device=training_config['device'],
                workers=training_config['workers'],
                patience=training_config['patience'],
                optimizer=training_config['optimizer'],
                lr0=training_config['lr0'],
                lrf=training_config['lrf'],
                momentum=training_config['momentum'],
                weight_decay=training_config['weight_decay'],
                warmup_epochs=training_config['warmup_epochs'],
                warmup_momentum=training_config['warmup_momentum'],
                warmup_bias_lr=training_config['warmup_bias_lr'],
                # 数据增强
                hsv_h=aug_config['hsv_h'],
                hsv_s=aug_config['hsv_s'],
                hsv_v=aug_config['hsv_v'],
                degrees=aug_config['degrees'],
                translate=aug_config['translate'],
                scale=aug_config['scale'],
                shear=aug_config['shear'],
                perspective=aug_config['perspective'],
                flipud=aug_config['flipud'],
                fliplr=aug_config['fliplr'],
                mosaic=aug_config['mosaic'],
                mixup=aug_config['mixup'],
                copy_paste=aug_config['copy_paste'],
                # 其他
                cache=self.config['data'].get('cache', True),
                project='runs/train',
                name=f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                exist_ok=True,
                save_period=self.config['callbacks']['save_period']
            )

            # 记录训练指标
            metrics = results.results_dict
            mlflow.log_metrics({
                'mAP50': metrics.get('metrics/mAP50(B)', 0),
                'mAP50-95': metrics.get('metrics/mAP50-95(B)', 0),
                'precision': metrics.get('metrics/precision(B)', 0),
                'recall': metrics.get('metrics/recall(B)', 0)
            })

            # 保存最佳模型
            best_model_path = Path(results.save_dir) / 'weights' / 'best.pt'
            if self.config['mlflow'].get('log_model', True):
                mlflow.pytorch.log_model(
                    torch.load(best_model_path),
                    "model",
                    registered_model_name="forklift_detector"
                )

            # 记录artifacts
            if self.config['mlflow'].get('log_artifacts', True):
                mlflow.log_artifacts(str(Path(results.save_dir) / 'weights'))
                mlflow.log_artifacts(str(Path(results.save_dir)))

            print(f"训练完成! 最佳模型: {best_model_path}")
            return results

    def validate(self, model_path: str = None):
        """验证模型"""
        if model_path is None:
            model_path = 'runs/train/exp/weights/best.pt'

        model = YOLO(model_path)
        dataset_yaml = self.prepare_dataset()

        val_config = self.config['validation']
        results = model.val(
            data=dataset_yaml,
            conf=val_config['conf_thres'],
            iou=val_config['iou_thres'],
            max_det=val_config['max_det'],
            save_json=val_config['save_json'],
            save_hybrid=val_config['save_hybrid']
        )

        print(f"验证结果: mAP50={results.box.map50:.4f}, mAP50-95={results.box.map:.4f}")
        return results

    def export_model(self, model_path: str = None):
        """导出模型到多种格式"""
        if model_path is None:
            model_path = 'runs/train/exp/weights/best.pt'

        model = YOLO(model_path)
        export_config = self.config['export']

        exported_models = {}
        for fmt in export_config['format']:
            print(f"导出模型为 {fmt} 格式...")
            exported_path = model.export(
                format=fmt,
                imgsz=export_config['imgsz'],
                half=export_config['half'],
                dynamic=export_config['dynamic'],
                simplify=export_config.get('simplify', True),
                opset=export_config.get('opset', 12)
            )
            exported_models[fmt] = exported_path
            print(f"导出完成: {exported_path}")

        return exported_models


def main():
    parser = argparse.ArgumentParser(description="训练叉车检测模型")
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--mode", choices=["train", "val", "export", "all"],
                       default="all", help="运行模式")
    parser.add_argument("--model", help="模型路径（用于验证和导出）")

    args = parser.parse_args()

    pipeline = TrainingPipeline(args.config)

    if args.mode in ["train", "all"]:
        results = pipeline.train()
        model_path = Path(results.save_dir) / 'weights' / 'best.pt'
    else:
        model_path = args.model

    if args.mode in ["val", "all"]:
        pipeline.validate(model_path)

    if args.mode in ["export", "all"]:
        pipeline.export_model(model_path)


if __name__ == "__main__":
    main()
