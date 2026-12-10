"""
推理脚本示例
演示如何使用训练好的双摄像头融合网络进行推理
"""
import json
from pathlib import Path

from analysis.dual_camera import DualCameraInference


def main():
    # 配置参数
    model_path = './checkpoints/dual_camera/best_model.pth'
    view1_video = './test_data/view1/collision_001.mp4'
    view2_video = './test_data/view2/collision_001.mp4'
    output_path = './results/prediction.json'

    # 创建推理引擎
    print("Loading model...")
    inference = DualCameraInference(
        model_path=model_path,
        device='cuda',
        num_classes=24
    )

    # 单个预测
    print("Running inference...")
    result = inference.predict(
        view1_path=view1_video,
        view2_path=view2_video,
        return_features=True
    )

    print(f"\nPrediction Results:")
    print(f"Predicted Class: {result['class_name']}")
    print(f"Confidence: {result['confidence']:.4f}")

    # 获取Top-5预测
    print("\nTop-5 Predictions:")
    top_k = inference.get_top_k_predictions(view1_video, view2_video, k=5)
    for i, pred in enumerate(top_k, 1):
        print(f"{i}. {pred['class_name']}: {pred['confidence']:.4f}")

    # 保存结果
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump({
            'prediction': result['class_name'],
            'confidence': result['confidence'],
            'top_5': top_k
        }, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
