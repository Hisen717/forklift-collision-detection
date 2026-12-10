"""
批量视频碰撞检测测试（无GUI版本）
"""

import os
import sys
import json
import torch
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.realtime_detection import CollisionDetector


def test_single_video(video_path, model_path, output_dir):
    """测试单个视频文件"""
    print("\n" + "="*80)
    print(f"测试视频: {Path(video_path).name}")
    print("="*80)

    # 初始化检测器
    detector = CollisionDetector(model_path, num_frames=16, device='cpu')

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("错误: 无法打开视频")
        return None

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"分辨率: {width}x{height}")
    print(f"帧率: {fps} FPS")
    print(f"总帧数: {total_frames}")
    print(f"时长: {total_frames/fps:.1f}秒")

    # 处理视频
    collision_frames = []
    frame_count = 0
    start_time = datetime.now()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        pred, confidence, status = detector.process_frame(frame)

        if pred == 1:  # 碰撞
            collision_frames.append({
                "frame": frame_count,
                "timestamp": frame_count / fps,
                "confidence": confidence
            })

        # 每50帧打印进度
        if frame_count % 50 == 0:
            print(f"  进度: {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%)")

    cap.release()

    # 计算结果
    processing_time = (datetime.now() - start_time).total_seconds()
    has_collision = len(collision_frames) > 0
    collision_ratio = len(collision_frames) / frame_count if frame_count > 0 else 0
    avg_confidence = np.mean([f["confidence"] for f in collision_frames]) if collision_frames else 0

    result = {
        "video_path": video_path,
        "video_name": Path(video_path).name,
        "total_frames": frame_count,
        "collision_frames": len(collision_frames),
        "collision_ratio": collision_ratio,
        "has_collision": has_collision,
        "avg_confidence": avg_confidence,
        "processing_time": processing_time,
        "fps_processed": frame_count / processing_time if processing_time > 0 else 0,
        "collision_details": collision_frames[:20]  # 只保存前20个
    }

    print(f"\n检测结果:")
    print(f"  处理帧数: {frame_count}")
    print(f"  碰撞帧数: {len(collision_frames)}")
    print(f"  碰撞比例: {collision_ratio:.2%}")
    print(f"  平均置信度: {avg_confidence:.2%}")
    print(f"  判定: {'碰撞' if has_collision else '正常'}")
    print(f"  处理时间: {processing_time:.1f}秒")
    print(f"  处理速度: {result['fps_processed']:.1f} FPS")

    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description='批量视频碰撞检测测试')
    parser.add_argument('--model', type=str, required=True, help='模型路径')
    parser.add_argument('--video', type=str, required=True, help='视频文件路径')
    parser.add_argument('--output', type=str, default='test_results', help='输出目录')

    args = parser.parse_args()

    # 创建输出目录
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 测试视频
    result = test_single_video(args.video, args.model, output_dir)

    if result:
        # 保存结果
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        json_path = output_dir / f"result_{Path(args.video).stem}_{timestamp}.json"

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存: {json_path}")

        # 生成简单报告
        report = f"""# 碰撞检测测试报告

## 视频信息
- 文件: {result['video_name']}
- 总帧数: {result['total_frames']}
- 处理时间: {result['processing_time']:.1f}秒

## 检测结果
- 碰撞帧数: {result['collision_frames']}
- 碰撞比例: {result['collision_ratio']:.2%}
- 平均置信度: {result['avg_confidence']:.2%}
- 判定: {'碰撞' if result['has_collision'] else '正常'}

## 性能
- 处理速度: {result['fps_processed']:.1f} FPS
"""

        report_path = output_dir / f"report_{Path(args.video).stem}_{timestamp}.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"报告已保存: {report_path}")

    print("\n测试完成!")


if __name__ == "__main__":
    main()
