"""
完整数据处理管道示例脚本
"""
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from analysis.data import (
    VideoParser,
    DatasetSplitter,
    DataStatistics,
    create_dataloaders,
    VideoCache
)


def main():
    """运行完整的数据处理管道"""

    # 配置路径
    collision_video_dir = r".\collision_videos\视频"
    normal_video_dir = r".\normal_videos"
    output_dir = r".\datasets\processed"

    print("=" * 80)
    print("叉车碰撞检测 - 数据处理管道")
    print("=" * 80)

    # 步骤1: 解析视频文件
    print("\n[1/5] 解析视频文件...")
    parser = VideoParser(collision_video_dir, normal_video_dir)
    video_infos = parser.scan_all_videos()
    print(f"✓ 找到 {len(video_infos)} 个视频文件")

    # 步骤2: 生成数据统计报告
    print("\n[2/5] 生成数据统计报告...")
    stats = DataStatistics(video_infos)
    report = stats.generate_report(f"{output_dir}/statistics")
    print(f"✓ 统计报告已保存")

    # 步骤3: 划分数据集
    print("\n[3/5] 划分训练/验证/测试集...")
    splitter = DatasetSplitter(train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, random_seed=42)
    train_set, val_set, test_set = splitter.split(video_infos)
    splitter.save_splits(train_set, val_set, test_set, f"{output_dir}/splits")
    print(f"✓ 训练集: {len(train_set)}, 验证集: {len(val_set)}, 测试集: {len(test_set)}")

    # 步骤4: 创建数据加载器
    print("\n[4/5] 创建PyTorch数据加载器...")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        batch_size=4,
        num_workers=2,
        num_frames=16,
        target_size=(224, 224),
        cache_videos=False
    )
    print(f"✓ 训练批次: {len(train_loader)}, 验证批次: {len(val_loader)}, 测试批次: {len(test_loader)}")

    # 步骤5: 测试数据加载
    print("\n[5/5] 测试数据加载...")
    for batch_idx, (videos, labels, infos) in enumerate(train_loader):
        print(f"✓ 批次 {batch_idx + 1}: 视频形状={videos.shape}, 标签={labels.tolist()}")
        if batch_idx >= 2:  # 只测试前3个批次
            break

    print("\n" + "=" * 80)
    print("数据处理管道完成!")
    print("=" * 80)
    print(f"\n输出目录: {output_dir}")
    print(f"- 统计报告: {output_dir}/statistics/")
    print(f"- 数据划分: {output_dir}/splits/")
    print("\n可以开始训练模型了!")


if __name__ == "__main__":
    main()
