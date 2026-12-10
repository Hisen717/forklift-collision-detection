"""
碰撞原因分析系统测试脚本
验证碰撞检测和原因分析的准确性
"""

import os
import sys
import json
import torch
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
from collections import defaultdict

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.realtime_detection import CollisionDetector
from analysis.root_cause.rule_engine import RuleEngine


class CollisionAnalysisTester:
    """碰撞原因分析测试器"""

    def __init__(self, model_path: str, video_base_dir: str, output_dir: str):
        self.model_path = model_path
        self.video_base_dir = Path(video_base_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化检测器
        print("="*80)
        print("初始化碰撞原因分析测试系统")
        print("="*80)
        self.detector = CollisionDetector(model_path, num_frames=16)
        self.rule_engine = RuleEngine()

        # 测试结果
        self.test_results = []
        self.ground_truth_mapping = self._create_ground_truth_mapping()

    def _create_ground_truth_mapping(self) -> Dict[str, Dict]:
        """创建视频文件名到预期碰撞原因的映射"""
        return {
            "视频1：叉车直行碰撞到人": {
                "expected_collision": True,
                "expected_causes": ["PED001", "PED002"],  # 行人相关
                "description": "叉车直行碰撞到人"
            },
            "视频2：货物超载导致倾覆": {
                "expected_collision": True,
                "expected_causes": ["CAR001", "CAR002"],  # 货物超载、倾斜
                "description": "货物超载导致倾覆"
            },
            "视频3：叉车转弯时撞人": {
                "expected_collision": True,
                "expected_causes": ["PED001", "VIS001"],  # 行人、视野盲区
                "description": "叉车转弯时撞人"
            },
            "视频4：叉车速度过快急转弯倾覆": {
                "expected_collision": True,
                "expected_causes": ["SPD001", "SPD003"],  # 超速、高速转弯
                "description": "叉车速度过快急转弯倾覆"
            },
            "视频5：叉车转弯时撞人": {
                "expected_collision": True,
                "expected_causes": ["PED001", "VIS001"],  # 行人、视野盲区
                "description": "叉车转弯时撞人"
            },
            "视频6：叉车失控导致碰撞": {
                "expected_collision": True,
                "expected_causes": ["OPR003", "OPR004"],  # 操作失误
                "description": "叉车失控导致碰撞"
            },
            "视频7：叉车速度过快急转弯倾覆": {
                "expected_collision": True,
                "expected_causes": ["SPD001", "SPD003"],  # 超速、高速转弯
                "description": "叉车速度过快急转弯倾覆"
            },
            "视频8：叉车货物超宽导致货架倾覆": {
                "expected_collision": True,
                "expected_causes": ["CAR003", "ENV003"],  # 货物问题、环境
                "description": "叉车货物超宽导致货架倾覆"
            },
            "视频9：叉车撞击货架导致货架倾覆": {
                "expected_collision": True,
                "expected_causes": ["VIS002", "ENV003"],  # 视野、环境
                "description": "叉车撞击货架导致货架倾覆"
            },
            "叉车正常行驶": {
                "expected_collision": False,
                "expected_causes": [],
                "description": "叉车正常行驶"
            }
        }

    def analyze_video(self, video_path: str) -> Dict:
        """分析单个视频"""
        print(f"\n{'='*80}")
        print(f"分析视频: {video_path}")
        print(f"{'='*80}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"error": "无法打开视频"}

        # 视频信息
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"帧率: {fps} FPS")
        print(f"总帧数: {total_frames}")

        # 检测结果统计
        collision_detections = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            pred, confidence, status = self.detector.process_frame(frame)

            if pred == 1:  # 碰撞
                collision_detections.append({
                    "frame": frame_count,
                    "confidence": confidence,
                    "timestamp": frame_count / fps
                })

        cap.release()

        # 分析结果
        has_collision = len(collision_detections) > 0
        avg_confidence = np.mean([d["confidence"] for d in collision_detections]) if collision_detections else 0.0
        collision_ratio = len(collision_detections) / frame_count if frame_count > 0 else 0.0

        result = {
            "video_path": video_path,
            "total_frames": frame_count,
            "collision_frames": len(collision_detections),
            "collision_ratio": collision_ratio,
            "has_collision": has_collision,
            "avg_confidence": avg_confidence,
            "collision_detections": collision_detections[:10]  # 只保存前10个
        }

        print(f"\n检测结果:")
        print(f"  总帧数: {frame_count}")
        print(f"  碰撞帧数: {len(collision_detections)}")
        print(f"  碰撞比例: {collision_ratio:.2%}")
        print(f"  平均置信度: {avg_confidence:.2%}")
        print(f"  判定: {'碰撞' if has_collision else '正常'}")

        return result

    def test_single_video(self, video_folder: Path) -> Dict:
        """测试单个视频文件夹"""
        folder_name = video_folder.name

        # 查找视频文件
        video_files = list(video_folder.glob("*.mp4")) + list(video_folder.glob("*.avi"))
        if not video_files:
            return {"error": "未找到视频文件"}

        video_path = str(video_files[0])

        # 获取预期结果
        ground_truth = self.ground_truth_mapping.get(folder_name, {})
        expected_collision = ground_truth.get("expected_collision", None)
        expected_causes = ground_truth.get("expected_causes", [])

        # 分析视频
        analysis_result = self.analyze_video(video_path)

        # 验证结果
        detected_collision = analysis_result.get("has_collision", False)

        # 判断准确性
        if expected_collision is not None:
            is_correct = (detected_collision == expected_collision)
        else:
            is_correct = None  # 未知预期结果

        test_result = {
            "folder_name": folder_name,
            "video_path": video_path,
            "expected_collision": expected_collision,
            "detected_collision": detected_collision,
            "is_correct": is_correct,
            "expected_causes": expected_causes,
            "analysis": analysis_result,
            "timestamp": datetime.now().isoformat()
        }

        # 打印验证结果
        if is_correct is not None:
            status_icon = "✓" if is_correct else "✗"
            print(f"\n{status_icon} 验证结果: {'正确' if is_correct else '错误'}")
            print(f"  预期: {'碰撞' if expected_collision else '正常'}")
            print(f"  检测: {'碰撞' if detected_collision else '正常'}")

        return test_result

    def run_all_tests(self) -> List[Dict]:
        """运行所有测试"""
        print("\n" + "="*80)
        print("开始批量测试")
        print("="*80)

        # 查找所有视频文件夹
        video_folders = [f for f in self.video_base_dir.iterdir() if f.is_dir()]

        print(f"\n找到 {len(video_folders)} 个视频文件夹")

        for i, folder in enumerate(video_folders, 1):
            print(f"\n[{i}/{len(video_folders)}] 测试: {folder.name}")
            result = self.test_single_video(folder)
            self.test_results.append(result)

        return self.test_results

    def generate_report(self) -> str:
        """生成测试报告"""
        print("\n" + "="*80)
        print("生成测试报告")
        print("="*80)

        # 统计
        total_tests = len(self.test_results)
        tests_with_ground_truth = [r for r in self.test_results if r["is_correct"] is not None]
        correct_tests = [r for r in tests_with_ground_truth if r["is_correct"]]
        incorrect_tests = [r for r in tests_with_ground_truth if not r["is_correct"]]

        accuracy = len(correct_tests) / len(tests_with_ground_truth) if tests_with_ground_truth else 0.0

        # 生成报告
        report = f"""# 碰撞原因分析系统测试报告

## 测试概要

- **测试时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **模型路径**: {self.model_path}
- **测试视频数**: {total_tests}
- **有标注视频数**: {len(tests_with_ground_truth)}
- **检测正确数**: {len(correct_tests)}
- **检测错误数**: {len(incorrect_tests)}
- **准确率**: {accuracy:.2%}

## 详细结果

"""

        # 正确的检测
        if correct_tests:
            report += "### ✓ 检测正确\n\n"
            for result in correct_tests:
                report += f"- **{result['folder_name']}**\n"
                report += f"  - 预期: {'碰撞' if result['expected_collision'] else '正常'}\n"
                report += f"  - 检测: {'碰撞' if result['detected_collision'] else '正常'}\n"
                report += f"  - 碰撞帧比例: {result['analysis']['collision_ratio']:.2%}\n"
                report += f"  - 平均置信度: {result['analysis']['avg_confidence']:.2%}\n\n"

        # 错误的检测
        if incorrect_tests:
            report += "### ✗ 检测错误\n\n"
            for result in incorrect_tests:
                report += f"- **{result['folder_name']}**\n"
                report += f"  - 预期: {'碰撞' if result['expected_collision'] else '正常'}\n"
                report += f"  - 检测: {'碰撞' if result['detected_collision'] else '正常'}\n"
                report += f"  - 碰撞帧比例: {result['analysis']['collision_ratio']:.2%}\n"
                report += f"  - 平均置信度: {result['analysis']['avg_confidence']:.2%}\n"
                report += f"  - **问题**: {'漏检' if result['expected_collision'] else '误报'}\n\n"

        # 按场景类型统计
        report += "## 场景类型分析\n\n"

        scene_stats = defaultdict(lambda: {"total": 0, "correct": 0})
        for result in tests_with_ground_truth:
            causes = result.get("expected_causes", [])
            if not causes:
                scene_type = "正常行驶"
            elif any("PED" in c for c in causes):
                scene_type = "行人碰撞"
            elif any("SPD" in c for c in causes):
                scene_type = "超速相关"
            elif any("CAR" in c for c in causes):
                scene_type = "货物相关"
            else:
                scene_type = "其他"

            scene_stats[scene_type]["total"] += 1
            if result["is_correct"]:
                scene_stats[scene_type]["correct"] += 1

        for scene_type, stats in scene_stats.items():
            accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0.0
            report += f"- **{scene_type}**: {stats['correct']}/{stats['total']} ({accuracy:.1%})\n"

        # 保存报告
        report_path = self.output_dir / f"test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"\n报告已保存: {report_path}")

        # 保存JSON结果
        json_path = self.output_dir / f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.test_results, f, indent=2, ensure_ascii=False)

        print(f"JSON结果已保存: {json_path}")

        # 打印摘要
        print("\n" + "="*80)
        print("测试摘要")
        print("="*80)
        print(f"总测试数: {total_tests}")
        print(f"有标注数: {len(tests_with_ground_truth)}")
        print(f"正确数: {len(correct_tests)}")
        print(f"错误数: {len(incorrect_tests)}")
        print(f"准确率: {accuracy:.2%}")

        return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description='碰撞原因分析系统测试')
    parser.add_argument('--model', type=str, required=True,
                       help='模型路径')
    parser.add_argument('--videos', type=str, required=True,
                       help='测试视频目录')
    parser.add_argument('--output', type=str, default='test_results',
                       help='输出目录')

    args = parser.parse_args()

    # 创建测试器
    tester = CollisionAnalysisTester(
        model_path=args.model,
        video_base_dir=args.videos,
        output_dir=args.output
    )

    # 运行测试
    tester.run_all_tests()

    # 生成报告
    tester.generate_report()

    print("\n测试完成！")


if __name__ == "__main__":
    main()
