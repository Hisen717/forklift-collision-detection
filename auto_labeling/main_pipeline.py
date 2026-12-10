"""
自动标注主流程脚本
整合所有自动标注步骤的端到端流程
"""
import os
import sys
from pathlib import Path
import argparse
import json
from datetime import datetime

# 导入各个模块
from yolo_auto_label import YOLOAutoLabeler
from ensemble_labeling import EnsembleLabeler
from collision_labeling import CollisionLabeler
from quality_check import QualityChecker
from data_preprocessing import DataPreprocessor


class AutoLabelingPipeline:
    def __init__(self, config):
        """
        初始化自动标注流程

        Args:
            config: 配置字典
        """
        self.config = config
        self.results = {}

    def step1_yolo_labeling(self):
        """步骤1: YOLO自动标注"""
        print("\n" + "="*60)
        print("步骤1: YOLO自动标注")
        print("="*60)

        labeler = YOLOAutoLabeler(
            model_path=self.config['yolo_model'],
            conf_threshold=self.config['conf_threshold']
        )

        stats = labeler.batch_label(
            self.config['raw_image_dir'],
            self.config['temp_label_dir']
        )

        self.results['yolo_labeling'] = stats
        print(f"✓ YOLO标注完成: {stats['labeled_images']}/{stats['total_images']} 张图像")

        return stats

    def step2_ensemble_labeling(self):
        """步骤2: 多模型集成标注（可选）"""
        if not self.config.get('use_ensemble', False):
            print("\n跳过集成标注步骤")
            return None

        print("\n" + "="*60)
        print("步骤2: 多模型集成标注")
        print("="*60)

        labeler = EnsembleLabeler(
            model_paths=self.config['ensemble_models'],
            conf_threshold=self.config['conf_threshold'],
            iou_threshold=self.config['iou_threshold']
        )

        stats = labeler.batch_label(
            self.config['raw_image_dir'],
            self.config['temp_label_dir']
        )

        self.results['ensemble_labeling'] = stats
        print(f"✓ 集成标注完成: {stats['labeled_images']}/{stats['total_images']} 张图像")

        return stats

    def step3_collision_labeling(self):
        """步骤3: 碰撞场景标注"""
        print("\n" + "="*60)
        print("步骤3: 碰撞场景标注")
        print("="*60)

        labeler = CollisionLabeler(
            distance_threshold=self.config['collision_distance']
        )

        stats = labeler.batch_label_collisions(
            self.config['raw_image_dir'],
            self.config['temp_label_dir'],
            self.config['collision_json_dir']
        )

        self.results['collision_labeling'] = stats
        print(f"✓ 碰撞场景标注完成: {stats['collision_scenes']}/{stats['total_images']} 个碰撞场景")

        return stats

    def step4_quality_check(self):
        """步骤4: 质量检查"""
        print("\n" + "="*60)
        print("步骤4: 质量检查")
        print("="*60)

        checker = QualityChecker()

        stats = checker.check_dataset_quality(
            self.config['raw_image_dir'],
            self.config['temp_label_dir']
        )

        # 生成报告
        report_dir = Path(self.config['output_dir']) / 'quality_reports'
        report_dir.mkdir(parents=True, exist_ok=True)

        checker.generate_report(stats, report_dir / 'quality_report.txt')
        checker.visualize_quality(stats, report_dir)

        self.results['quality_check'] = stats
        print(f"✓ 质量检查完成: 质量分数 {stats['valid_boxes']/max(stats['total_boxes'],1)*100:.2f}/100")

        return stats

    def step5_data_preprocessing(self):
        """步骤5: 数据预处理和划分"""
        print("\n" + "="*60)
        print("步骤5: 数据预处理和划分")
        print("="*60)

        preprocessor = DataPreprocessor(
            target_size=(self.config['image_size'], self.config['image_size']),
            train_ratio=self.config['train_ratio'],
            val_ratio=self.config['val_ratio'],
            test_ratio=self.config['test_ratio']
        )

        # 划分数据集
        stats = preprocessor.split_dataset(
            self.config['raw_image_dir'],
            self.config['temp_label_dir'],
            self.config['dataset_dir']
        )

        # 创建data.yaml
        preprocessor.create_data_yaml(
            self.config['dataset_dir'],
            class_names=self.config['class_names']
        )

        self.results['data_preprocessing'] = stats
        print(f"✓ 数据预处理完成: train={stats['train']}, val={stats['val']}, test={stats['test']}")

        return stats

    def run(self):
        """运行完整流程"""
        print("\n" + "="*60)
        print("自动标注流程启动")
        print("="*60)
        print(f"原始图像目录: {self.config['raw_image_dir']}")
        print(f"输出目录: {self.config['output_dir']}")

        start_time = datetime.now()

        try:
            # 执行各个步骤
            self.step1_yolo_labeling()

            if self.config.get('use_ensemble', False):
                self.step2_ensemble_labeling()

            self.step3_collision_labeling()
            self.step4_quality_check()
            self.step5_data_preprocessing()

            # 保存结果摘要
            self.save_summary()

            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            print("\n" + "="*60)
            print("✓ 自动标注流程完成")
            print("="*60)
            print(f"总耗时: {duration:.2f} 秒")
            print(f"结果保存在: {self.config['output_dir']}")

            return True

        except Exception as e:
            print(f"\n✗ 流程执行失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def save_summary(self):
        """保存结果摘要"""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'results': self.results
        }

        summary_path = Path(self.config['output_dir']) / 'labeling_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n结果摘要已保存: {summary_path}")


def create_default_config(raw_image_dir, output_dir):
    """创建默认配置"""
    return {
        # 输入输出路径
        'raw_image_dir': raw_image_dir,
        'output_dir': output_dir,
        'temp_label_dir': os.path.join(output_dir, 'temp_labels'),
        'collision_json_dir': os.path.join(output_dir, 'collision_jsons'),
        'dataset_dir': os.path.join(output_dir, 'datasets'),

        # 模型配置
        'yolo_model': 'yolov8x.pt',
        'use_ensemble': False,
        'ensemble_models': ['yolov8x.pt', 'yolov8l.pt'],

        # 检测参数
        'conf_threshold': 0.7,
        'iou_threshold': 0.5,
        'collision_distance': 50,

        # 数据集配置
        'image_size': 640,
        'train_ratio': 0.7,
        'val_ratio': 0.2,
        'test_ratio': 0.1,
        'class_names': ['person', 'vehicle']
    }


def main():
    parser = argparse.ArgumentParser(description='自动标注主流程')
    parser.add_argument('--image_dir', type=str, required=True, help='原始图像目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--config', type=str, help='配置文件路径（JSON格式）')
    parser.add_argument('--use_ensemble', action='store_true', help='使用多模型集成')
    parser.add_argument('--conf', type=float, default=0.7, help='置信度阈值')

    args = parser.parse_args()

    # 加载配置
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        config = create_default_config(args.image_dir, args.output_dir)

    # 命令行参数覆盖
    config['raw_image_dir'] = args.image_dir
    config['output_dir'] = args.output_dir
    config['use_ensemble'] = args.use_ensemble
    config['conf_threshold'] = args.conf

    # 创建输出目录
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(config['temp_label_dir'], exist_ok=True)
    os.makedirs(config['collision_json_dir'], exist_ok=True)

    # 运行流程
    pipeline = AutoLabelingPipeline(config)
    success = pipeline.run()

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
