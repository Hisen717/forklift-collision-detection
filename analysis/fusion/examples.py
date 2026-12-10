"""
示例代码和使用教程
Examples and Usage Tutorial
"""

import torch
import numpy as np
from pathlib import Path

# 示例1: 基本使用
def example_basic_usage():
    """基本使用示例"""
    print("="*60)
    print("Example 1: Basic Usage")
    print("="*60)

    from analysis.fusion import create_system, SystemConfig

    # 创建系统
    config = SystemConfig(
        d_model=256,
        num_heads=8,
        num_fusion_layers=3,
        temporal_length=16
    )
    system = create_system(config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = system.to(device)

    # 准备输入数据
    batch_size = 2
    video = torch.randn(batch_size, 3, 16, 224, 224).to(device)
    sensor = torch.randn(batch_size, 16, 10).to(device)
    env = torch.randn(batch_size, 8).to(device)

    # 推理
    result = system.inference(video=video, sensor=sensor, env=env)

    print(f"\nResults:")
    print(f"  Collision detected: {result['collision_detected']}")
    print(f"  Collision probability: {result['collision_probability']:.4f}")
    print(f"  Risk level: {result['risk_level']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"\nModality weights:")
    for modality, weight in result['modality_weights'].items():
        print(f"  {modality}: {weight:.4f}")


# 示例2: 处理缺失模态
def example_missing_modality():
    """缺失模态处理示例"""
    print("\n" + "="*60)
    print("Example 2: Handling Missing Modalities")
    print("="*60)

    from analysis.fusion import create_system, SystemConfig

    config = SystemConfig()
    system = create_system(config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = system.to(device)

    # 场景1: 缺失视频
    print("\nScenario 1: Missing video")
    sensor = torch.randn(1, 16, 10).to(device)
    env = torch.randn(1, 8).to(device)

    result1 = system.inference(video=None, sensor=sensor, env=env)
    print(f"  Missing: {result1['missing_modalities']}")
    print(f"  Collision prob: {result1['collision_probability']:.4f}")
    print(f"  Confidence: {result1['confidence']:.4f}")

    # 场景2: 缺失传感器
    print("\nScenario 2: Missing sensor")
    video = torch.randn(1, 3, 16, 224, 224).to(device)

    result2 = system.inference(video=video, sensor=None, env=env)
    print(f"  Missing: {result2['missing_modalities']}")
    print(f"  Collision prob: {result2['collision_probability']:.4f}")
    print(f"  Confidence: {result2['confidence']:.4f}")

    # 场景3: 只有环境数据
    print("\nScenario 3: Only environment data")
    result3 = system.inference(video=None, sensor=None, env=env)
    print(f"  Missing: {result3['missing_modalities']}")
    print(f"  Collision prob: {result3['collision_probability']:.4f}")
    print(f"  Confidence: {result3['confidence']:.4f}")


# 示例3: 训练模型
def example_training():
    """训练示例"""
    print("\n" + "="*60)
    print("Example 3: Training Model")
    print("="*60)

    from analysis.fusion import (
        TransformerMultimodalFusion,
        MultimodalTrainer,
        MultimodalCollisionDataset
    )
    from torch.utils.data import DataLoader

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建模型
    model = TransformerMultimodalFusion(
        video_input_channels=3,
        sensor_input_dim=10,
        env_input_dim=8,
        d_model=256,
        num_heads=8,
        num_fusion_layers=3,
        num_risk_classes=5
    )

    print(f"\nModel created:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 注意: 实际使用时需要准备真实数据集
    print("\nTo train the model:")
    print("  1. Prepare your dataset (MultimodalCollisionDataset)")
    print("  2. Create DataLoaders")
    print("  3. Initialize MultimodalTrainer")
    print("  4. Call trainer.train(num_epochs)")

    print("\nExample code:")
    print("""
    # 创建数据集
    train_dataset = MultimodalCollisionDataset('./data', split='train')
    val_dataset = MultimodalCollisionDataset('./data', split='val')

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    # 创建训练器
    trainer = MultimodalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=1e-4
    )

    # 训练
    trainer.train(num_epochs=50)
    """)


# 示例4: 时间对齐
def example_temporal_alignment():
    """时间对齐示例"""
    print("\n" + "="*60)
    print("Example 4: Temporal Alignment")
    print("="*60)

    from analysis.fusion import TemporalAligner, MultiRateTemporalFusion

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建对齐器
    aligner = TemporalAligner(d_model=256, alignment_method='attention').to(device)

    # 不同采样率的数据
    video_feat = torch.randn(4, 30, 256).to(device)    # 30fps
    sensor_feat = torch.randn(4, 100, 256).to(device)  # 100Hz

    print(f"\nOriginal shapes:")
    print(f"  Video: {video_feat.shape} (30fps)")
    print(f"  Sensor: {sensor_feat.shape} (100Hz)")

    # 对齐到相同长度
    aligned_sensor = aligner(sensor_feat, target_length=30)
    print(f"\nAfter alignment:")
    print(f"  Video: {video_feat.shape}")
    print(f"  Sensor: {aligned_sensor.shape}")

    # 多采样率融合
    fusion = MultiRateTemporalFusion(
        d_model=256,
        video_fps=30,
        sensor_hz=100,
        target_fps=30
    ).to(device)

    fused, aligned_v, aligned_s = fusion(video_feat, sensor_feat)
    print(f"\nFused features: {fused.shape}")


# 示例5: 批量推理
def example_batch_inference():
    """批量推理示例"""
    print("\n" + "="*60)
    print("Example 5: Batch Inference")
    print("="*60)

    from analysis.fusion import create_system, SystemConfig

    config = SystemConfig()
    system = create_system(config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = system.to(device)

    # 批量数据
    batch_size = 8
    video_batch = torch.randn(batch_size, 3, 16, 224, 224).to(device)
    sensor_batch = torch.randn(batch_size, 16, 10).to(device)
    env_batch = torch.randn(batch_size, 8).to(device)

    print(f"\nProcessing batch of {batch_size} samples...")

    # 批量推理
    system.eval()
    with torch.no_grad():
        output = system.forward(
            video=video_batch,
            sensor=sensor_batch,
            env=env_batch,
            training=False
        )

    collision_probs = output['collision_prob'].cpu().numpy()
    risk_levels = torch.softmax(output['risk_level'], dim=1).cpu().numpy()

    print(f"\nResults:")
    print(f"  Collision probabilities: {collision_probs.flatten()}")
    print(f"  Risk levels shape: {risk_levels.shape}")
    print(f"  Average collision prob: {collision_probs.mean():.4f}")


# 示例6: 模型保存和加载
def example_save_load():
    """模型保存和加载示例"""
    print("\n" + "="*60)
    print("Example 6: Save and Load Model")
    print("="*60)

    from analysis.fusion import create_system, load_pretrained_system, SystemConfig

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建并保存模型
    config = SystemConfig()
    system = create_system(config)

    checkpoint_path = './checkpoints/example_model.pth'
    Path('./checkpoints').mkdir(exist_ok=True)

    checkpoint = {
        'model_state_dict': system.state_dict(),
        'config': config,
        'epoch': 0,
        'metrics': {'loss': 0.0, 'accuracy': 0.0}
    }

    torch.save(checkpoint, checkpoint_path)
    print(f"\nModel saved to: {checkpoint_path}")

    # 加载模型
    loaded_system = load_pretrained_system(checkpoint_path, config, device)
    print(f"Model loaded successfully")

    # 验证
    video = torch.randn(1, 3, 16, 224, 224).to(device)
    sensor = torch.randn(1, 16, 10).to(device)
    env = torch.randn(1, 8).to(device)

    result = loaded_system.inference(video=video, sensor=sensor, env=env)
    print(f"\nInference result:")
    print(f"  Collision prob: {result['collision_probability']:.4f}")


# 示例7: 自定义配置
def example_custom_config():
    """自定义配置示例"""
    print("\n" + "="*60)
    print("Example 7: Custom Configuration")
    print("="*60)

    from analysis.fusion import create_system, SystemConfig

    # 自定义配置
    custom_config = SystemConfig(
        # 模型参数
        d_model=512,              # 更大的特征维度
        num_heads=16,             # 更多注意力头
        num_fusion_layers=6,      # 更深的网络
        dim_feedforward=2048,
        dropout=0.2,

        # 输入维度
        video_input_channels=3,
        sensor_input_dim=15,      # 更多传感器通道
        env_input_dim=12,         # 更多环境特征

        # 时序参数
        video_fps=60,             # 更高帧率
        sensor_hz=200,            # 更高采样率
        target_fps=30,
        temporal_length=32,       # 更长的时序

        # 鲁棒性参数
        modality_dropout_prob=0.4,
        enable_imputation=True,

        # 输出参数
        num_risk_classes=7        # 更细粒度的风险分类
    )

    system = create_system(custom_config)

    total_params = sum(p.numel() for p in system.parameters())
    print(f"\nCustom model statistics:")
    print(f"  d_model: {custom_config.d_model}")
    print(f"  num_heads: {custom_config.num_heads}")
    print(f"  num_fusion_layers: {custom_config.num_fusion_layers}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Model size: {total_params * 4 / 1024 / 1024:.2f} MB")


def main():
    """运行所有示例"""
    print("\n" + "="*70)
    print(" "*15 + "Multimodal Fusion Examples")
    print("="*70)

    try:
        example_basic_usage()
        example_missing_modality()
        example_training()
        example_temporal_alignment()
        example_batch_inference()
        example_save_load()
        example_custom_config()

        print("\n" + "="*70)
        print(" "*20 + "All examples completed!")
        print("="*70 + "\n")

    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
