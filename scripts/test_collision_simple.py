"""
简化版碰撞检测测试脚本
专注于碰撞检测准确性验证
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

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.realtime_detection import CollisionDetector


class SimpleCollisionTester:
    """简化版碰撞测试器"""

    def __init__(self, model_path: str, video_base_dir: str, output_dir: str):
        self.model_path = model_path
        self.video_base_dir = Path(video_base_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("="*80)
        print("初始化碰撞检测测试系统")
        print("="*80)
        print(f"模型: {model_path}")
        print(f"视频目录: {video_base_dir}")
        print(f"输出目录: {output_dir}")

        # 初始化检测器
        self.detector = CollisionDetector(model_path, num_frames=16, device='cpu')

        # 测试结果
        self.test_results = []
        self.ground_truth = self._create_ground_truth()

    def _create_ground_truth(self):
        """创建预期结果映射"""
        return {
            "叉车正常行驶": False,
            "视频1：叉车直行碰撞到人": True,
            "视频2：货物超载导致倾覆": True,
            "视频3：叉车转弯时撞人": True,
            "视频4：叉车速度过快急转弯倾覆": True,
            "视频5：叉车转弯时撞人": True,
            "视频6：叉车失控导致碰撞": True,
            "视频7：叉车速度过快急转弯倾覆": True,
            "视频8：叉车货物超宽导致货架倾覆": True,
            "视频9：叉车撞击货架导致货架倾覆": True,
        }

    def analyze_video(self, video_path: str):
        """分析单个视频"""
        print(f"\n{'='*80}")
        print(f"分析: {Path(video_path).name}")
        print(f"{'='*80}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("错误: 无法打开视频")
            return None

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"���率: {fps} FPS, 总帧数: {total_frames}")

        collision_count = 0
        frame_count = 0
        confidences = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            pred, confidence, status = self.detector.process_frame(frame)

            if pred == 1:  # 碰撞
                collision_count += 1
                confidences.append(confidence)

            # 每100帧打印进度
            if frame_count % 100 == 0:
                print(f"  处理进度: {frame_count}/{total_frames} 帧")

        cap.release()

        has_collision = collision_count > 0
        collision_ratio = collision_count / frame_count if frame_count > 0 else 0
        avg_confidence = np.mean(confidences) if confidences else 0

        print(f"\n结果:")
        print(f"  总帧数: {frame_count}")
        print(f"  碰撞帧数: {collision_count}")
        print(f"  碰撞比例: {collision_ratio:.2%}")
        print(f"  平均置信度: {avg_confidence:.2%}")
        print(f"  判定: {'碰撞' if has_collision else '正常'}")

        return {
            "total_frames": frame_count,
            "collision_frames": collision_count,
            "collision_ratio": collision_ratio,
            "has_collision": has_collision,
            "avg_confidence": avg_confidence
        }

    def test_video_folder(self, folder: Path):
        """测试单个视频文件夹"""
        folder_name = folder.name
        print(f"\n测试场景: {folder_name}")

        # 查找视频文件
        video_files = list(folder.glob("*.mp4")) + list(folder.glob("*.avi"))
        if not video_files:
            print("  未找到视频文件")
            return None

        video_path = str(video_files[0])
        expected = self.ground_truth.get(folder_name)

        # 分析视频
        result = self.analyze_video(video_path)
        if result is None:
            return None

        detected = result["has_collision"]
        is_correct = (detected == expected) if expected is not None else None

        test_result = {
            "folder_name": folder_name,
            "video_path": video_path,
            "expected": expected,
            "detected": detected,
            "correct": is_correct,
            "details": result,
            "timestamp": datetime.now().isoformat()
        }

        if is_correct is not None:
            status = "正确" if is_correct else "错误"
            print(f"\n验证: {status}")
            print(f"  预期: {'碰撞' if expected else '正常'}")
            print(f"  检测: {'碰撞' if detected else '正常'}")

        return test_result

    def run_all_tests(self):
        """运行所有测试"""
        print("\n" + "="*80)
        print("开始批量测试")
        print("="*80)

        folders = [f for f in self.video_base_dir.iterdir() if f.is_dir()]
        print(f"\n找到 {len(folders)} 个视频文件夹\n")

        for i, folder in enumerate(folders, 1):
            print(f"\n[{i}/{len(folders)}] {folder.name}")
            result = self.test_video_folder(folder)
            if result:
                self.test_results.append(result)

        return self.test_results

    def generate_report(self):
        """生成测试报告"""
        print("\n" + "="*80)
        print("生成测试报告")
        print("="*80)

        total = len(self.test_results)
        with_gt = [r for r in self.test_results if r["correct"] is not None]
        correct = [r for r in with_gt if r["correct"]]
        incorrect = [r for r in with_gt if not r["correct"]]

        accuracy = len(correct) / len(with_gt) if with_gt else 0

        # Markdown报告
        report = f"""# 碰撞检测系统测试报告

## 测试概要

- 测试时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 模型: {self.model_path}
- 测试视频数: {total}
- 有标注数: {len(with_gt)}
- 正确数: {len(correct)}
- 错误数: {len(incorrect)}
- 准确率: {accuracy:.2%}

## 详细结果

### 检测正确 ({len(correct)})

"""
        for r in correct:
            report += f"- {r['folder_name']}\n"
            report += f"  - 预期: {'碰撞' if r['expected'] else '正常'}\n"
            report += f"  - 检测: {'碰撞' if r['detected'] else '正常'}\n"
            report += f"  - 碰撞帧比例: {r['details']['collision_ratio']:.2%}\n"
            report += f"  - 置信度: {r['details']['avg_confidence']:.2%}\n\n"

        if incorrect:
            report += f"\n### 检测错误 ({len(incorrect)})\n\n"
            for r in incorrect:
                report += f"- {r['folder_name']}\n"
                report += f"  - 预期: {'碰撞' if r['expected'] else '正常'}\n"
                report += f"  - 检测: {'碰撞' if r['detected'] else '正常'}\n"
                report += f"  - 碰撞帧比例: {r['details']['collision_ratio']:.2%}\n"
                report += f"  - 置信度: {r['details']['avg_confidence']:.2%}\n"
                report += f"  - 问题: {'漏检' if r['expected'] else '误报'}\n\n"

        # 保存报告
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = self.output_dir / f"test_report_{timestamp}.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\nMarkdown报告: {report_path}")

        # 保存JSON
        json_path = self.output_dir / f"test_results_{timestamp}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.test_results, f, indent=2, ensure_ascii=False)
        print(f"JSON结果: {json_path}")

        # 打印摘要
        print("\n" + "="*80)
        print("测试摘要")
        print("="*80)
        print(f"总测试数: {total}")
        print(f"有标注数: {len(with_gt)}")
        print(f"正确数: {len(correct)}")
        print(f"错误数: {len(incorrect)}")
        print(f"准确率: {accuracy:.2%}")

        return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description='碰撞检测系统测试')
    parser.add_argument('--model', type=str, required=True, help='模型路径')
    parser.add_argument('--videos', type=str, required=True, help='测试视频目录')
    parser.add_argument('--output', type=str, default='test_results', help='输出目录')

    args = parser.parse_args()

    tester = SimpleCollisionTester(
        model_path=args.model,
        video_base_dir=args.videos,
        output_dir=args.output
    )

    tester.run_all_tests()
    tester.generate_report()

    print("\n测试完成!")


if __name__ == "__main__":
    main()
