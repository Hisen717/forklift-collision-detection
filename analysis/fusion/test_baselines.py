"""
Quick Test Script for Baseline Methods
快速测试脚本：验证所有基线方法是否正常工作
"""

import torch
import sys
import os

# 添加路径
sys.path.append('/c/Users/余海信/forklift-collision-detection/analysis/fusion')

from baseline_methods import SimpleFusion, MMFormer, MBT


def test_baseline_methods():
    """测试所有基线方法"""
    print("="*70)
    print("Testing Baseline Methods")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # 参数设置
    batch_size = 4
    temporal_len = 16
    d_model = 256

    # 模拟输入数据
    video_feat = torch.randn(batch_size, temporal_len, d_model).to(device)
    sensor_feat = torch.randn(batch_size, temporal_len, d_model).to(device)
    env_feat = torch.randn(batch_size, d_model).to(device)

    print(f"\nInput shapes:")
    print(f"  Video: {video_feat.shape}")
    print(f"  Sensor: {sensor_feat.shape}")
    print(f"  Environment: {env_feat.shape}")

    # 测试所有方法
    models = {
        'SimpleFusion': SimpleFusion(d_model, d_model, d_model),
        'MMFormer': MMFormer(d_model, num_heads=8, num_layers=3),
        'MBT': MBT(d_model, num_heads=8, num_bottleneck_tokens=4, num_layers=3)
    }

    print("\n" + "="*70)
    print("Testing Models")
    print("="*70)

    for name, model in models.items():
        print(f"\n{name}:")
        model = model.to(device)
        model.eval()

        try:
            with torch.no_grad():
                output = model(video_feat, sensor_feat, env_feat)

            print(f"  [OK] Forward pass successful")
            print(f"  - Collision prob shape: {output.collision_prob.shape}")
            print(f"  - Risk level shape: {output.risk_level.shape}")
            print(f"  - Fused features shape: {output.fused_features.shape}")
            print(f"  - Parameters: {sum(p.numel() for p in model.parameters()):,}")

            if output.attention_maps:
                print(f"  - Attention maps: {len(output.attention_maps)} layers")

            # 测试缺失模态
            print(f"  Testing missing modalities...")
            output_no_video = model(None, sensor_feat, env_feat)
            print(f"    [OK] No video: {output_no_video.collision_prob.shape}")

            output_no_sensor = model(video_feat, None, env_feat)
            print(f"    [OK] No sensor: {output_no_sensor.collision_prob.shape}")

            output_no_env = model(video_feat, sensor_feat, None)
            print(f"    [OK] No environment: {output_no_env.collision_prob.shape}")

        except Exception as e:
            print(f"  [ERROR] Error: {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*70)
    print("All tests completed!")
    print("="*70)


if __name__ == "__main__":
    test_baseline_methods()
