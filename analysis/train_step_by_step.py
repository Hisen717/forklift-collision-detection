"""
分步骤训练脚本 - 避免重复训练浪费算力
支持从任意步骤开始训练
"""

import argparse
import json
from pathlib import Path
from train_end_to_end import EndToEndTrainer


def main():
    parser = argparse.ArgumentParser(description='分步骤训练叉车碰撞检测系统')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--start-step', type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 7, 8],
                        help='从哪个步骤开始训练 (1-8)')
    parser.add_argument('--end-step', type=int, default=8, choices=[1, 2, 3, 4, 5, 6, 7, 8],
                        help='在哪个步骤结束训练 (1-8)')

    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 创建训练器
    trainer = EndToEndTrainer(config)

    print("\n" + "="*80)
    print(f"🎯 分步骤训练: 步骤 {args.start_step} 到 步骤 {args.end_step}")
    print("="*80)

    try:
        # 步骤1: 准备数据 (总是需要)
        if args.start_step <= 1:
            print("\n执行步骤1: 数据准备")
            train_loader, val_loader, test_loader, train_set, val_set, test_set = \
                trainer.step1_prepare_data()
        else:
            print("\n跳过步骤1，加载已有数据...")
            # 从保存的splits加载数据
            from analysis.data.dataset import create_dataloaders

            splits_dir = Path(config['output_dir']) / 'splits'
            with open(splits_dir / 'train_split.json', 'r') as f:
                train_set = json.load(f)
            with open(splits_dir / 'val_split.json', 'r') as f:
                val_set = json.load(f)
            with open(splits_dir / 'test_split.json', 'r') as f:
                test_set = json.load(f)

            train_loader, val_loader, test_loader = create_dataloaders(
                train_set=train_set,
                val_set=val_set,
                test_set=test_set,
                batch_size=config['batch_size'],
                num_workers=config['num_workers'],
                num_frames=config['num_frames'],
                target_size=tuple(config['target_size']),
                cache_videos=config['cache_videos']
            )
            print(f"✅ 数据加载完成")

        models = {}

        # 步骤2: YOLO检测
        if args.start_step <= 2 <= args.end_step:
            print("\n执行步骤2: YOLO目标检测")
            models['yolo'] = trainer.step2_train_yolo_detection()

        # 步骤3: 双摄像头融合网络
        if args.start_step <= 3 <= args.end_step:
            print("\n执行步骤3: 双摄像头融合网络训练")
            dual_camera_model, dual_camera_history = \
                trainer.step3_train_dual_camera_fusion(train_loader, val_loader)
            models['dual_camera'] = dual_camera_model

        # 步骤4: 时序因果推理模型
        if args.start_step <= 4 <= args.end_step:
            print("\n执行步骤4: 时序因果推理模型训练")
            temporal_model, temporal_history = \
                trainer.step4_train_temporal_reasoning(train_loader, val_loader)
            models['temporal'] = temporal_model

        # 步骤5: 碰撞原因分类器
        if args.start_step <= 5 <= args.end_step:
            print("\n执行步骤5: 碰撞原因分类器训练")
            classifier_model, classifier_history = \
                trainer.step5_train_classifier(train_loader, val_loader)
            models['classifier'] = classifier_model

        # 步骤6: 多模态融合网络
        if args.start_step <= 6 <= args.end_step:
            print("\n执行步骤6: 多模态融合网络训练")
            fusion_system, fusion_history = \
                trainer.step6_train_multimodal_fusion(train_loader, val_loader)
            models['fusion'] = fusion_system

        # 步骤7: 系统评估
        if args.start_step <= 7 <= args.end_step:
            print("\n执行步骤7: 系统评估")
            results = trainer.step7_evaluate_system(test_loader, models)

        # 步骤8: 生成报告
        if args.start_step <= 8 <= args.end_step:
            print("\n执行步骤8: 生成报告")
            if 'results' in locals():
                report = trainer.step8_generate_report(results)

        print("\n" + "="*80)
        print(f"🎉 步骤 {args.start_step} 到 {args.end_step} 训练完成！")
        print("="*80)

    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
