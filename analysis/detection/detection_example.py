"""
YOLO检测集成示例
演示如何使用检测管道处理视频
"""
from pathlib import Path
import json

from analysis.detection import DetectionPipeline


def main():
    # 配置参数
    model_path = './datasets/train2/weights/best.pt'
    input_video = './collision_videos/collision_001.mp4'
    output_video = './results/detection_output.mp4'
    output_json = './results/detection_results.json'

    # 创建检测管道
    print("Initializing detection pipeline...")
    pipeline = DetectionPipeline(
        model_path=model_path,
        conf_threshold=0.5,
        device='cuda',
        enable_tracking=True
    )

    # 处理视频
    print("Processing video...")
    results = pipeline.process_video(
        video_path=input_video,
        output_path=output_video,
        visualize=True
    )

    print(f"Processed {len(results)} frames")

    # 提取用于融合网络的特征
    print("Extracting features for fusion network...")
    fusion_features = pipeline.get_features_for_fusion(results)

    # 统计检测结果
    total_detections = sum(len(r['detections']) for r in results)
    total_tracks = sum(len(r['tracks']) if r['tracks'] else 0 for r in results)

    print(f"\nDetection Summary:")
    print(f"Total detections: {total_detections}")
    print(f"Total tracks: {total_tracks}")

    # 保存结果
    output_dir = Path(output_json).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        'total_frames': len(results),
        'total_detections': total_detections,
        'total_tracks': total_tracks,
        'feature_shapes': {
            k: v.shape if hasattr(v, 'shape') else None
            for k, v in fusion_features.items()
        }
    }

    with open(output_json, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nResults saved to {output_json}")
    print(f"Visualization saved to {output_video}")


if __name__ == '__main__':
    main()
