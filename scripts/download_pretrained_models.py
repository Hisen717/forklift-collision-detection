"""
预训练模型下载脚本
自动下载和缓存视频理解模型
"""

import os
import sys
from pathlib import Path
import logging
import argparse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_videomae(cache_dir: str = None):
    """下载 VideoMAE 模型"""
    logger.info("=" * 60)
    logger.info("下载 VideoMAE 模型")
    logger.info("=" * 60)

    try:
        from transformers import VideoMAEModel, VideoMAEForVideoClassification

        logger.info("下载 VideoMAE-Base 模型...")
        model = VideoMAEModel.from_pretrained(
            "MCG-NJU/videomae-base",
            cache_dir=cache_dir
        )
        logger.info("✓ VideoMAE-Base 下载完成")

        logger.info("下载 VideoMAE-Base-Finetuned-Kinetics 模型...")
        model_ft = VideoMAEForVideoClassification.from_pretrained(
            "MCG-NJU/videomae-base-finetuned-kinetics",
            cache_dir=cache_dir
        )
        logger.info("✓ VideoMAE-Base-Finetuned-Kinetics 下载完成")

        # 显示模型信息
        num_params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(f"模型参数量: {num_params:.2f}M")

        return True

    except Exception as e:
        logger.error(f"✗ VideoMAE 下载失败: {e}")
        return False


def download_timesformer(cache_dir: str = None):
    """下载 TimeSformer 模型"""
    logger.info("=" * 60)
    logger.info("下载 TimeSformer 模型")
    logger.info("=" * 60)

    try:
        from transformers import TimesformerModel, TimesformerForVideoClassification

        logger.info("下载 TimeSformer-Base 模型...")
        model = TimesformerModel.from_pretrained(
            "facebook/timesformer-base-finetuned-k400",
            cache_dir=cache_dir
        )
        logger.info("✓ TimeSformer-Base 下载完成")

        num_params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(f"模型参数量: {num_params:.2f}M")

        return True

    except Exception as e:
        logger.error(f"✗ TimeSformer 下载失败: {e}")
        return False


def download_x3d(cache_dir: str = None):
    """下载 X3D 模型"""
    logger.info("=" * 60)
    logger.info("下载 X3D 模型")
    logger.info("=" * 60)

    try:
        import torchvision.models.video as video_models

        logger.info("下载 X3D-S 模型...")
        model_s = video_models.x3d_s(pretrained=True)
        logger.info("✓ X3D-S 下载完成")

        logger.info("下载 X3D-M 模型...")
        model_m = video_models.x3d_m(pretrained=True)
        logger.info("✓ X3D-M 下载完成")

        logger.info("下载 X3D-L 模型...")
        model_l = video_models.x3d_l(pretrained=True)
        logger.info("✓ X3D-L 下载完成")

        # 显示模型信息
        params_s = sum(p.numel() for p in model_s.parameters()) / 1e6
        params_m = sum(p.numel() for p in model_m.parameters()) / 1e6
        params_l = sum(p.numel() for p in model_l.parameters()) / 1e6

        logger.info(f"X3D-S 参数量: {params_s:.2f}M")
        logger.info(f"X3D-M 参数量: {params_m:.2f}M")
        logger.info(f"X3D-L 参数量: {params_l:.2f}M")

        return True

    except Exception as e:
        logger.error(f"✗ X3D 下载失败: {e}")
        return False


def download_slowfast(cache_dir: str = None):
    """下载 SlowFast 模型"""
    logger.info("=" * 60)
    logger.info("下载 SlowFast 模型")
    logger.info("=" * 60)

    try:
        import torch

        logger.info("下载 SlowFast-R50 模型...")
        model = torch.hub.load(
            'facebookresearch/pytorchvideo',
            'slowfast_r50',
            pretrained=True
        )
        logger.info("✓ SlowFast-R50 下载完成")

        return True

    except Exception as e:
        logger.error(f"✗ SlowFast 下载失败: {e}")
        return False


def download_i3d(cache_dir: str = None):
    """下载 I3D 模型"""
    logger.info("=" * 60)
    logger.info("下载 I3D 模型")
    logger.info("=" * 60)

    try:
        import torchvision.models.video as video_models

        logger.info("下载 I3D-R50 模型...")
        model = video_models.r3d_18(pretrained=True)
        logger.info("✓ I3D-R50 下载完成")

        return True

    except Exception as e:
        logger.error(f"✗ I3D 下载失败: {e}")
        return False


def download_mvit(cache_dir: str = None):
    """下载 MViT 模型"""
    logger.info("=" * 60)
    logger.info("下载 MViT 模型")
    logger.info("=" * 60)

    try:
        import torch

        logger.info("下载 MViT-Base 模型...")
        model = torch.hub.load(
            'facebookresearch/pytorchvideo',
            'mvit_base_16x4',
            pretrained=True
        )
        logger.info("✓ MViT-Base 下载完成")

        return True

    except Exception as e:
        logger.error(f"✗ MViT 下载失败: {e}")
        return False


def check_dependencies():
    """检查依赖是否安装"""
    logger.info("检查依赖...")

    dependencies = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'transformers': 'Hugging Face Transformers',
    }

    missing = []
    for module, name in dependencies.items():
        try:
            __import__(module)
            logger.info(f"✓ {name} 已安装")
        except ImportError:
            logger.warning(f"✗ {name} 未安装")
            missing.append(module)

    if missing:
        logger.error(f"缺少依赖: {', '.join(missing)}")
        logger.info("请运行: pip install -r requirements-video-models.txt")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(
        description='下载预训练视频模型'
    )
    parser.add_argument(
        '--models',
        nargs='+',
        choices=['videomae', 'timesformer', 'x3d', 'slowfast', 'i3d', 'mvit', 'all'],
        default=['all'],
        help='要下载的模型 (默认: all)'
    )
    parser.add_argument(
        '--cache-dir',
        type=str,
        default=None,
        help='模型缓存目录 (默认: ~/.cache)'
    )
    parser.add_argument(
        '--skip-check',
        action='store_true',
        help='跳过依赖检查'
    )

    args = parser.parse_args()

    # 检查依赖
    if not args.skip_check:
        if not check_dependencies():
            sys.exit(1)

    # 设置缓存目录
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"使用缓存目录: {cache_dir}")
    else:
        cache_dir = None

    # 下载模型
    models_to_download = args.models
    if 'all' in models_to_download:
        models_to_download = ['videomae', 'timesformer', 'x3d']

    results = {}

    for model_name in models_to_download:
        if model_name == 'videomae':
            results['videomae'] = download_videomae(cache_dir)
        elif model_name == 'timesformer':
            results['timesformer'] = download_timesformer(cache_dir)
        elif model_name == 'x3d':
            results['x3d'] = download_x3d(cache_dir)
        elif model_name == 'slowfast':
            results['slowfast'] = download_slowfast(cache_dir)
        elif model_name == 'i3d':
            results['i3d'] = download_i3d(cache_dir)
        elif model_name == 'mvit':
            results['mvit'] = download_mvit(cache_dir)

    # 总结
    logger.info("=" * 60)
    logger.info("下载总结")
    logger.info("=" * 60)

    success_count = sum(1 for v in results.values() if v)
    total_count = len(results)

    for model_name, success in results.items():
        status = "✓ 成功" if success else "✗ 失败"
        logger.info(f"{model_name:15s}: {status}")

    logger.info(f"\n成功: {success_count}/{total_count}")

    if success_count == total_count:
        logger.info("所有模型下载完成!")
        return 0
    else:
        logger.warning("部分模型下载失败，请检查网络连接和依赖安装")
        return 1


if __name__ == '__main__':
    sys.exit(main())
