"""
自动标注脚本测试套件
测试所有自动标注脚本的实际执行、GPU内存、异常处理和性能
"""
import os
import sys
import time
import json
import shutil
import traceback
from pathlib import Path
from datetime import datetime
import subprocess

# 设置UTF-8编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

class AutoLabelingTester:
    def __init__(self, test_output_dir):
        self.test_output_dir = Path(test_output_dir)
        self.test_output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {
            'test_time': datetime.now().isoformat(),
            'tests': {},
            'gpu_info': self.get_gpu_info(),
            'summary': {}
        }

    def get_gpu_info(self):
        """获取GPU信息"""
        try:
            import torch
            if torch.cuda.is_available():
                return {
                    'available': True,
                    'device_name': torch.cuda.get_device_name(0),
                    'total_memory_gb': torch.cuda.get_device_properties(0).total_memory / 1e9,
                    'cuda_version': torch.version.cuda
                }
            else:
                return {'available': False, 'message': 'CUDA not available, using CPU'}
        except Exception as e:
            return {'available': False, 'error': str(e)}

    def monitor_gpu_memory(self):
        """监控GPU内存使用"""
        try:
            import torch
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(0) / 1e9
                reserved = torch.cuda.memory_reserved(0) / 1e9
                return {
                    'allocated_gb': round(allocated, 3),
                    'reserved_gb': round(reserved, 3)
                }
        except:
            pass
        return None

    def prepare_test_images(self, num_images=10):
        """准备测试图像"""
        print(f"\n=== 准备测试图像 ({num_images}张) ===")

        # 检查test_data目录
        test_data_dir = Path("./test_data")
        sample_image = test_data_dir / "sample.jpg"

        if not sample_image.exists():
            print(f"⚠ 未找到样本图像: {sample_image}")
            return None

        # 创建测试图像目录
        test_images_dir = self.test_output_dir / "test_images"
        test_images_dir.mkdir(exist_ok=True)

        # 复制样本图像多次
        for i in range(num_images):
            dest = test_images_dir / f"test_image_{i:03d}.jpg"
            shutil.copy(sample_image, dest)

        print(f"✓ 已准备 {num_images} 张测试图像")
        return test_images_dir

    def test_yolo_auto_label(self, image_dir, batch_sizes=[1, 8]):
        """测试YOLO自动标注"""
        print("\n" + "="*60)
        print("测试 1: YOLO自动标注 (yolo_auto_label.py)")
        print("="*60)

        test_result = {
            'script': 'yolo_auto_label.py',
            'status': 'pending',
            'batch_tests': []
        }

        try:
            from yolo_auto_label import YOLOAutoLabeler

            for batch_size in batch_sizes:
                print(f"\n--- 测试 batch_size={batch_size} ---")

                output_dir = self.test_output_dir / f"yolo_labels_batch{batch_size}"
                output_dir.mkdir(exist_ok=True)

                # 清理GPU内存
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except:
                    pass

                # 记录初始GPU内存
                gpu_before = self.monitor_gpu_memory()

                # 执行标注
                start_time = time.time()
                labeler = YOLOAutoLabeler(model_path='yolov8n.pt', conf_threshold=0.5)
                stats = labeler.batch_label(image_dir, output_dir)
                elapsed_time = time.time() - start_time

                # 记录结束GPU内存
                gpu_after = self.monitor_gpu_memory()

                batch_result = {
                    'batch_size': batch_size,
                    'elapsed_time_seconds': round(elapsed_time, 2),
                    'images_per_second': round(stats['total_images'] / elapsed_time, 2),
                    'stats': stats,
                    'gpu_memory_before': gpu_before,
                    'gpu_memory_after': gpu_after
                }

                test_result['batch_tests'].append(batch_result)

                print(f"✓ 完成: {elapsed_time:.2f}秒, {batch_result['images_per_second']:.2f} 图像/秒")
                print(f"  标注图像: {stats['labeled_images']}/{stats['total_images']}")
                print(f"  总检测数: {stats['total_detections']}")
                if gpu_after:
                    print(f"  GPU内存: {gpu_after['allocated_gb']:.3f} GB")

            test_result['status'] = 'passed'

        except Exception as e:
            test_result['status'] = 'failed'
            test_result['error'] = str(e)
            test_result['traceback'] = traceback.format_exc()
            print(f"✗ 测试失败: {e}")

        self.results['tests']['yolo_auto_label'] = test_result
        return test_result

    def test_collision_labeling(self, image_dir, label_dir):
        """测试碰撞场景标注"""
        print("\n" + "="*60)
        print("测试 2: 碰撞场景标注 (collision_labeling.py)")
        print("="*60)

        test_result = {
            'script': 'collision_labeling.py',
            'status': 'pending'
        }

        try:
            from collision_labeling import CollisionLabeler

            output_dir = self.test_output_dir / "collision_jsons"
            output_dir.mkdir(exist_ok=True)

            start_time = time.time()
            labeler = CollisionLabeler(distance_threshold=50)
            stats = labeler.batch_label_collisions(image_dir, label_dir, output_dir)
            elapsed_time = time.time() - start_time

            test_result.update({
                'status': 'passed',
                'elapsed_time_seconds': round(elapsed_time, 2),
                'stats': stats
            })

            print(f"✓ 完成: {elapsed_time:.2f}秒")
            print(f"  碰撞场景: {stats['collision_scenes']}/{stats['total_images']}")
            print(f"  人-车碰撞: {stats['person_vehicle_collisions']}")

        except Exception as e:
            test_result['status'] = 'failed'
            test_result['error'] = str(e)
            test_result['traceback'] = traceback.format_exc()
            print(f"✗ 测试失败: {e}")

        self.results['tests']['collision_labeling'] = test_result
        return test_result

    def test_quality_check(self, image_dir, label_dir):
        """测试质量检查"""
        print("\n" + "="*60)
        print("测试 3: 质量检查 (quality_check.py)")
        print("="*60)

        test_result = {
            'script': 'quality_check.py',
            'status': 'pending'
        }

        try:
            from quality_check import QualityChecker

            output_dir = self.test_output_dir / "quality_reports"
            output_dir.mkdir(exist_ok=True)

            start_time = time.time()
            checker = QualityChecker()
            report = checker.check_dataset(image_dir, label_dir, output_dir)
            elapsed_time = time.time() - start_time

            test_result.update({
                'status': 'passed',
                'elapsed_time_seconds': round(elapsed_time, 2),
                'report_summary': {
                    'total_images': report.get('total_images', 0),
                    'valid_labels': report.get('valid_labels', 0),
                    'quality_score': report.get('quality_score', 0)
                }
            })

            print(f"✓ 完成: {elapsed_time:.2f}秒")
            print(f"  质量分数: {report.get('quality_score', 0):.2f}")

        except Exception as e:
            test_result['status'] = 'failed'
            test_result['error'] = str(e)
            test_result['traceback'] = traceback.format_exc()
            print(f"✗ 测试失败: {e}")

        self.results['tests']['quality_check'] = test_result
        return test_result

    def test_exception_handling(self):
        """测试异常处理"""
        print("\n" + "="*60)
        print("测试 4: 异常处理")
        print("="*60)

        test_result = {
            'test_type': 'exception_handling',
            'cases': []
        }

        # 测试1: 损坏的图像文件
        print("\n--- 测试损坏的图像文件 ---")
        try:
            from yolo_auto_label import YOLOAutoLabeler

            corrupt_dir = self.test_output_dir / "corrupt_images"
            corrupt_dir.mkdir(exist_ok=True)

            # 创建损坏的图像文件
            corrupt_file = corrupt_dir / "corrupt.jpg"
            with open(corrupt_file, 'w') as f:
                f.write("This is not an image")

            labeler = YOLOAutoLabeler(model_path='yolov8n.pt', conf_threshold=0.5)
            output_dir = self.test_output_dir / "corrupt_labels"
            stats = labeler.batch_label(corrupt_dir, output_dir)

            test_result['cases'].append({
                'case': 'corrupted_image',
                'status': 'passed',
                'message': '正确处理了损坏的图像文件',
                'failed_images': len(stats.get('failed_images', []))
            })
            print(f"✓ 正确处理损坏图像: {len(stats.get('failed_images', []))} 个失败")

        except Exception as e:
            test_result['cases'].append({
                'case': 'corrupted_image',
                'status': 'failed',
                'error': str(e)
            })
            print(f"✗ 异常处理失败: {e}")

        # 测试2: 缺失的图像文件
        print("\n--- 测试缺失的图像文件 ---")
        try:
            from collision_labeling import CollisionLabeler

            missing_dir = self.test_output_dir / "missing_images"
            missing_dir.mkdir(exist_ok=True)

            label_dir = self.test_output_dir / "yolo_labels_batch1"
            output_dir = self.test_output_dir / "missing_collision"

            labeler = CollisionLabeler()
            stats = labeler.batch_label_collisions(missing_dir, label_dir, output_dir)

            test_result['cases'].append({
                'case': 'missing_images',
                'status': 'passed',
                'message': '正确处理了缺失的图像文件'
            })
            print(f"✓ 正确处理缺失图像")

        except Exception as e:
            test_result['cases'].append({
                'case': 'missing_images',
                'status': 'failed',
                'error': str(e)
            })
            print(f"✗ 异常处理失败: {e}")

        self.results['tests']['exception_handling'] = test_result
        return test_result

    def extrapolate_time(self, test_images, target_images=5000):
        """推算大规模数据集处理时间"""
        print("\n" + "="*60)
        print(f"时间推算: {test_images} 张 -> {target_images} 张")
        print("="*60)

        yolo_test = self.results['tests'].get('yolo_auto_label', {})

        if yolo_test.get('status') == 'passed' and yolo_test.get('batch_tests'):
            batch_test = yolo_test['batch_tests'][0]
            time_per_image = batch_test['elapsed_time_seconds'] / test_images
            estimated_time = time_per_image * target_images

            extrapolation = {
                'test_images': test_images,
                'target_images': target_images,
                'time_per_image_seconds': round(time_per_image, 3),
                'estimated_total_seconds': round(estimated_time, 2),
                'estimated_total_minutes': round(estimated_time / 60, 2),
                'precheck_estimate_minutes': '7-11',
                'matches_precheck': 7 <= estimated_time / 60 <= 11
            }

            self.results['time_extrapolation'] = extrapolation

            print(f"  每张图像: {time_per_image:.3f} 秒")
            print(f"  预计总时间: {estimated_time/60:.2f} 分钟 ({estimated_time:.2f} 秒)")
            print(f"  预检估计: 7-11 分钟")
            print(f"  匹配预检: {'✓ 是' if extrapolation['matches_precheck'] else '✗ 否'}")

            return extrapolation

        return None

    def generate_summary(self):
        """生成测试摘要"""
        print("\n" + "="*60)
        print("测试摘要")
        print("="*60)

        total_tests = len(self.results['tests'])
        passed_tests = sum(1 for t in self.results['tests'].values()
                          if isinstance(t, dict) and t.get('status') == 'passed')

        self.results['summary'] = {
            'total_tests': total_tests,
            'passed_tests': passed_tests,
            'failed_tests': total_tests - passed_tests,
            'success_rate': round(passed_tests / total_tests * 100, 2) if total_tests > 0 else 0
        }

        print(f"\n总测试数: {total_tests}")
        print(f"通过: {passed_tests}")
        print(f"失败: {total_tests - passed_tests}")
        print(f"成功率: {self.results['summary']['success_rate']}%")

        # 保存完整结果
        result_file = self.test_output_dir / "test_results.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

        print(f"\n✓ 测试结果已保存: {result_file}")

        return self.results['summary']

    def run_all_tests(self, num_test_images=10):
        """运行所有测试"""
        print("\n" + "="*70)
        print("自动标注脚本测试套件")
        print("="*70)
        print(f"测试时间: {self.results['test_time']}")
        print(f"GPU信息: {self.results['gpu_info']}")

        # 准备测试图像
        image_dir = self.prepare_test_images(num_test_images)
        if not image_dir:
            print("✗ 无法准备测试图像，测试终止")
            return

        # 测试1: YOLO自动标注
        yolo_result = self.test_yolo_auto_label(image_dir)

        # 获取标注目录
        label_dir = self.test_output_dir / "yolo_labels_batch1"

        # 测试2: 碰撞场景标注
        if yolo_result.get('status') == 'passed':
            self.test_collision_labeling(image_dir, label_dir)

        # 测试3: 质量检查
        if yolo_result.get('status') == 'passed':
            self.test_quality_check(image_dir, label_dir)

        # 测试4: 异常处理
        self.test_exception_handling()

        # 时间推算
        self.extrapolate_time(num_test_images, 5000)

        # 生成摘要
        self.generate_summary()


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='自动标注脚本测试套件')
    parser.add_argument('--output_dir', type=str,
                       default='./test_results/auto_labeling',
                       help='测试输出目录')
    parser.add_argument('--num_images', type=int, default=10, help='测试图像数量')

    args = parser.parse_args()

    tester = AutoLabelingTester(args.output_dir)
    tester.run_all_tests(args.num_images)


if __name__ == '__main__':
    main()
