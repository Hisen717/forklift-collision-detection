"""
实时叉车碰撞检测系统
使用训练好的模型进行实时视频流检测
"""

import torch
import torch.nn as nn
import torchvision.models.video as video_models
import cv2
import numpy as np
from collections import deque
import time


class CollisionDetector:
    """实时碰撞检测器"""

    def __init__(self, model_path, num_frames=16, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_frames = num_frames
        self.frame_buffer = deque(maxlen=num_frames)

        # 加载模型
        print(f"[加载] 模型: {model_path}")
        self.model = self.load_model(model_path)
        self.model.eval()

        # 统计信息
        self.frame_count = 0
        self.detection_count = 0
        self.fps = 0

        print(f"[就绪] 设备: {self.device}")
        print(f"[就绪] 缓冲帧数: {num_frames}")

    def load_model(self, model_path):
        """加载训练好的模型"""
        # 加载权重
        checkpoint = torch.load(model_path, map_location=self.device)

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # 检查是否有backbone前缀
        has_backbone_prefix = any(k.startswith('backbone.') for k in state_dict.keys())

        if has_backbone_prefix:
            # 使用包装模型结构
            class CollisionModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.backbone = video_models.r3d_18(pretrained=False)
                    self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)

                def forward(self, x):
                    return self.backbone(x)

            model = CollisionModel()
            model.load_state_dict(state_dict)
        else:
            # 使用标准模型结构
            model = video_models.r3d_18(pretrained=False)
            model.fc = nn.Linear(model.fc.in_features, 2)
            model.load_state_dict(state_dict)

        return model.to(self.device)

    def preprocess_frame(self, frame):
        """预处理单帧"""
        # Resize到112x112
        frame = cv2.resize(frame, (112, 112))
        # BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # 归一化
        frame = frame.astype(np.float32) / 255.0
        return frame

    def predict(self, frames):
        """预测视频片段"""
        # 转换为tensor: (T, H, W, C) -> (C, T, H, W)
        frames = np.array(frames)
        frames = frames.transpose(3, 0, 1, 2)
        frames = torch.FloatTensor(frames).unsqueeze(0)  # 添加batch维度

        # 标准化 (ImageNet统计)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        frames = (frames - mean) / std

        # 推理
        frames = frames.to(self.device)
        with torch.no_grad():
            outputs = self.model(frames)
            probs = torch.softmax(outputs, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred].item()

        return pred, confidence

    def process_frame(self, frame):
        """处理单帧并返回检测结果"""
        self.frame_count += 1

        # 预处理并添加到缓冲区
        processed_frame = self.preprocess_frame(frame)
        self.frame_buffer.append(processed_frame)

        # 缓冲区未满，返回正常
        if len(self.frame_buffer) < self.num_frames:
            return 0, 0.0, "缓冲中..."

        # 预测
        pred, confidence = self.predict(list(self.frame_buffer))

        if pred == 1:  # 碰撞
            self.detection_count += 1
            status = "⚠️ 碰撞风险"
        else:  # 正常
            status = "✓ 正常"

        return pred, confidence, status

    def draw_info(self, frame, pred, confidence, status):
        """在帧上绘制检测信息"""
        h, w = frame.shape[:2]

        # 背景框
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        # 状态文本
        if pred == 1:  # 碰撞
            color = (0, 0, 255)  # 红色
            cv2.rectangle(frame, (10, 10), (w-10, 120), (0, 0, 255), 3)
        else:  # 正常
            color = (0, 255, 0)  # 绿色

        # 绘制文本
        cv2.putText(frame, status, (20, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.2%}", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return frame


def detect_video_file(video_path, model_path, output_path=None):
    """检测视频文件"""
    print("\n" + "="*80)
    print("叉车碰撞检测 - 视频文件检测")
    print("="*80)

    # 初始化检测器
    detector = CollisionDetector(model_path)

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {video_path}")
        return

    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n[视频] {video_path}")
    print(f"  分辨率: {width}x{height}")
    print(f"  帧率: {fps} FPS")
    print(f"  总帧数: {total_frames}")

    # 输出视频
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"\n[输出] {output_path}")

    print("\n[检测] 开始处理...")
    print("按 'q' 退出\n")

    # 处理视频
    start_time = time.time()
    frame_times = deque(maxlen=30)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 计算FPS
        frame_start = time.time()

        # 检测
        pred, confidence, status = detector.process_frame(frame)

        # 绘制信息
        frame = detector.draw_info(frame, pred, confidence, status)

        # 更新FPS
        frame_times.append(time.time() - frame_start)
        detector.fps = 1.0 / np.mean(frame_times) if frame_times else 0

        # 显示
        cv2.imshow('Forklift Collision Detection', frame)

        # 保存
        if writer:
            writer.write(frame)

        # 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 清理
    elapsed_time = time.time() - start_time
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # 统计
    print("\n" + "="*80)
    print("检测完成")
    print("="*80)
    print(f"处理帧数: {detector.frame_count}")
    print(f"检测到碰撞: {detector.detection_count} 次")
    print(f"处理时间: {elapsed_time:.2f} 秒")
    print(f"平均FPS: {detector.frame_count / elapsed_time:.2f}")


def detect_webcam(model_path, camera_id=0):
    """实时摄像头检测"""
    print("\n" + "="*80)
    print("叉车碰撞检测 - 实时摄像头检测")
    print("="*80)

    # 初始化检测器
    detector = CollisionDetector(model_path)

    # 打开摄像头
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头: {camera_id}")
        return

    print(f"\n[摄像头] ID: {camera_id}")
    print("\n[检测] 实时检测中...")
    print("按 'q' 退出\n")

    # 处理视频流
    frame_times = deque(maxlen=30)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 计算FPS
        frame_start = time.time()

        # 检测
        pred, confidence, status = detector.process_frame(frame)

        # 绘制信息
        frame = detector.draw_info(frame, pred, confidence, status)

        # 更新FPS
        frame_times.append(time.time() - frame_start)
        detector.fps = 1.0 / np.mean(frame_times) if frame_times else 0

        # 显示
        cv2.imshow('Forklift Collision Detection', frame)

        # 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 清理
    cap.release()
    cv2.destroyAllWindows()

    print("\n[完成] 检测结束")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='叉车碰撞实时检测')
    parser.add_argument('--model', type=str, required=True,
                       help='模型路径 (best_model.pth)')
    parser.add_argument('--video', type=str, default=None,
                       help='视频文件路径（不指定则使用摄像头）')
    parser.add_argument('--output', type=str, default=None,
                       help='输出视频路径')
    parser.add_argument('--camera', type=int, default=0,
                       help='摄像头ID (默认: 0)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备: cuda 或 cpu')

    args = parser.parse_args()

    if args.video:
        # 视频文件检测
        detect_video_file(args.video, args.model, args.output)
    else:
        # 实时摄像头检测
        detect_webcam(args.model, args.camera)


if __name__ == "__main__":
    main()
