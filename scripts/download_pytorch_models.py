"""
使用PyTorch官方预训练模型
不依赖Hugging Face，直接从PyTorch Hub下载
"""

import torch
import torchvision
from pathlib import Path
import sys

def download_r3d_models():
    """下载3D ResNet模型（视频分类）"""
    print("\n" + "="*80)
    print("[下载] 3D ResNet-18 (视频分类模型)")
    print("="*80)

    try:
        # R3D_18 - 在Kinetics-400上预训练
        print("\n正在下载 R3D-18 模型...")
        model = torchvision.models.video.r3d_18(pretrained=True)
        print("[OK] R3D-18 下载成功")
        print(f"  - 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print(f"  - 输入: (batch, 3, frames, H, W)")
        print(f"  - 输出: 400类 (Kinetics-400)")

        # 保存模型
        save_dir = Path("models/pretrained/pytorch")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "r3d_18_kinetics400.pth")
        print(f"[OK] 模型已保存到: {save_dir / 'r3d_18_kinetics400.pth'}")

        return model
    except Exception as e:
        print(f"[ERROR] 下载失败: {e}")
        return None


def download_mc3_models():
    """下载MC3模型（Mixed Convolution 3D）"""
    print("\n" + "="*80)
    print("[下载] MC3-18 (混合3D卷积模型)")
    print("="*80)

    try:
        print("\n正在下载 MC3-18 模型...")
        model = torchvision.models.video.mc3_18(pretrained=True)
        print("[OK] MC3-18 下载成功")
        print(f"  - 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print(f"  - 特点: 2D+3D混合卷积，速度更快")

        # 保存模型
        save_dir = Path("models/pretrained/pytorch")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "mc3_18_kinetics400.pth")
        print(f"[OK] 模型已保存到: {save_dir / 'mc3_18_kinetics400.pth'}")

        return model
    except Exception as e:
        print(f"[ERROR] 下载失败: {e}")
        return None


def download_resnet_2d():
    """下载2D ResNet作为特征提取器"""
    print("\n" + "="*80)
    print("[下载] ResNet-50 (2D特征提取器)")
    print("="*80)

    try:
        print("\n正在下载 ResNet-50 模型...")
        model = torchvision.models.resnet50(pretrained=True)
        print("[OK] ResNet-50 下载成功")
        print(f"  - 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print(f"  - 用途: 逐帧提取特征，然后用时序模型处理")

        # 保存模型
        save_dir = Path("models/pretrained/pytorch")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "resnet50_imagenet.pth")
        print(f"[OK] 模型已保存到: {save_dir / 'resnet50_imagenet.pth'}")

        return model
    except Exception as e:
        print(f"[ERROR] 下载失败: {e}")
        return None


def test_model(model, model_name):
    """测试模型是否可用"""
    print(f"\n[测试] 测试 {model_name} 模型...")

    try:
        model.eval()

        if "r3d" in model_name.lower() or "mc3" in model_name.lower():
            # 3D模型测试
            dummy_input = torch.randn(1, 3, 16, 112, 112)  # (batch, channels, frames, H, W)
        else:
            # 2D模型测试
            dummy_input = torch.randn(1, 3, 224, 224)  # (batch, channels, H, W)

        with torch.no_grad():
            output = model(dummy_input)

        print(f"[OK] 模型测试通过")
        print(f"  - 输入形状: {dummy_input.shape}")
        print(f"  - 输出形状: {output.shape}")
        return True

    except Exception as e:
        print(f"[ERROR] 测试失败: {e}")
        return False


def main():
    print("\n" + "="*80)
    print("PyTorch官方预训练模型下载器")
    print("="*80)
    print("\n推荐模型：")
    print("1. R3D-18: 3D ResNet，在Kinetics-400上预训练")
    print("2. MC3-18: 混合3D卷积，速度更快")
    print("3. ResNet-50: 2D特征提取器")
    print("\n这些模型都在大规模视频/图像数据上预训练过")
    print("可以直接用于叉车碰撞检测的迁移学习")

    # 下载模型
    models = {}

    print("\n" + "="*80)
    print("开始下载模型...")
    print("="*80)

    # 1. 下载R3D-18（推荐用于视频分类）
    r3d_model = download_r3d_models()
    if r3d_model:
        models['r3d_18'] = r3d_model
        test_model(r3d_model, 'R3D-18')

    # 2. 下载MC3-18（速度更快）
    mc3_model = download_mc3_models()
    if mc3_model:
        models['mc3_18'] = mc3_model
        test_model(mc3_model, 'MC3-18')

    # 3. 下载ResNet-50（2D特征提取）
    resnet_model = download_resnet_2d()
    if resnet_model:
        models['resnet50'] = resnet_model
        test_model(resnet_model, 'ResNet-50')

    # 总结
    print("\n" + "="*80)
    print("下载完成总结")
    print("="*80)
    print(f"\n成功下载 {len(models)} 个模型:")
    for name in models.keys():
        print(f"  - {name}")

    print("\n模型保存位置: models/pretrained/pytorch/")
    print("\n下一步:")
    print("1. 使用这些模型作为特征提取器")
    print("2. 在叉车数据上微调")
    print("3. 运行: python analysis/few_shot/finetune.py")

    return models


if __name__ == "__main__":
    models = main()
