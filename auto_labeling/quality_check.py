"""
标注质量检查模块
验证自动标注的质量并生成评估报告
"""
import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
from collections import defaultdict


class QualityChecker:
    def __init__(self):
        """初始化质量检查器"""
        self.quality_metrics = defaultdict(list)

    def check_label_file(self, label_path, img_width, img_height):
        """
        检查单个标注文件的质量

        Args:
            label_path: 标注文件路径
            img_width: 图像宽度
            img_height: 图像高度

        Returns:
            质量检查结果
        """
        issues = []
        valid_boxes = 0

        if not os.path.exists(label_path):
            return {'valid': False, 'issues': ['标注文件不存在'], 'valid_boxes': 0}

        with open(label_path, 'r') as f:
            lines = f.readlines()

        if not lines:
            return {'valid': True, 'issues': ['空标注文件'], 'valid_boxes': 0}

        for idx, line in enumerate(lines):
            parts = line.strip().split()

            # 检查格式
            if len(parts) < 5:
                issues.append(f"行{idx+1}: 格式错误，字段数不足")
                continue

            try:
                cls_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                # 检查类别ID
                if cls_id < 0:
                    issues.append(f"行{idx+1}: 类别ID无效 ({cls_id})")

                # 检查坐标范围
                if not (0 <= x_center <= 1):
                    issues.append(f"行{idx+1}: x_center超出范围 ({x_center})")
                if not (0 <= y_center <= 1):
                    issues.append(f"行{idx+1}: y_center超出范围 ({y_center})")
                if not (0 < width <= 1):
                    issues.append(f"行{idx+1}: width超出范围 ({width})")
                if not (0 < height <= 1):
                    issues.append(f"行{idx+1}: height超出范围 ({height})")

                # 检查边界框是否过小或过大
                if width < 0.01 or height < 0.01:
                    issues.append(f"行{idx+1}: 边界框过小")
                if width > 0.95 or height > 0.95:
                    issues.append(f"行{idx+1}: 边界框过大")

                # 检查边界框是否超出图像边界
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2

                if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
                    issues.append(f"行{idx+1}: 边界框超出图像边界")

                if not issues or len(issues) == 0:
                    valid_boxes += 1

            except ValueError as e:
                issues.append(f"行{idx+1}: 数值解析错误 ({e})")

        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'valid_boxes': valid_boxes,
            'total_boxes': len(lines)
        }

    def check_dataset_quality(self, image_dir, label_dir):
        """
        检查整个数据集的质量

        Args:
            image_dir: 图像目录
            label_dir: 标注目录

        Returns:
            数据集质量报告
        """
        image_dir = Path(image_dir)
        label_dir = Path(label_dir)

        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))

        stats = {
            'total_images': len(image_files),
            'valid_labels': 0,
            'invalid_labels': 0,
            'empty_labels': 0,
            'missing_labels': 0,
            'total_boxes': 0,
            'valid_boxes': 0,
            'issues_summary': defaultdict(int),
            'box_size_distribution': [],
            'class_distribution': defaultdict(int)
        }

        for img_path in tqdm(image_files, desc="质量检查"):
            # 读取图像尺寸
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]

            # 检查标注文件
            label_path = label_dir / f"{img_path.stem}.txt"

            if not label_path.exists():
                stats['missing_labels'] += 1
                continue

            result = self.check_label_file(label_path, w, h)

            if result['valid']:
                stats['valid_labels'] += 1
            else:
                stats['invalid_labels'] += 1

            if result['total_boxes'] == 0:
                stats['empty_labels'] += 1

            stats['total_boxes'] += result['total_boxes']
            stats['valid_boxes'] += result['valid_boxes']

            # 统计问题类型
            for issue in result['issues']:
                issue_type = issue.split(':')[1].strip().split(',')[0] if ':' in issue else issue
                stats['issues_summary'][issue_type] += 1

            # 统计边界框大小和类别分布
            if label_path.exists():
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            try:
                                cls_id = int(parts[0])
                                width = float(parts[3])
                                height = float(parts[4])
                                area = width * height

                                stats['box_size_distribution'].append(area)
                                stats['class_distribution'][cls_id] += 1
                            except:
                                pass

        return stats

    def generate_report(self, stats, output_path):
        """
        生成质量评估报告

        Args:
            stats: 统计信息
            output_path: 输出报告路径
        """
        report = []
        report.append("=" * 60)
        report.append("自动标注质量评估报告")
        report.append("=" * 60)
        report.append("")

        # 基本统计
        report.append("## 基本统计")
        report.append(f"总图像数: {stats['total_images']}")
        report.append(f"有效标注: {stats['valid_labels']} ({stats['valid_labels']/max(stats['total_images'],1)*100:.1f}%)")
        report.append(f"无效标注: {stats['invalid_labels']}")
        report.append(f"空标注: {stats['empty_labels']}")
        report.append(f"缺失标注: {stats['missing_labels']}")
        report.append("")

        # 边界框统计
        report.append("## 边界框统计")
        report.append(f"总边界框数: {stats['total_boxes']}")
        report.append(f"有效边界框: {stats['valid_boxes']} ({stats['valid_boxes']/max(stats['total_boxes'],1)*100:.1f}%)")
        report.append(f"平均每张图像: {stats['total_boxes']/max(stats['total_images'],1):.2f}")
        report.append("")

        # 类别分布
        report.append("## 类别分布")
        for cls_id, count in sorted(stats['class_distribution'].items()):
            cls_name = 'person' if cls_id == 0 else 'vehicle'
            report.append(f"  类别{cls_id} ({cls_name}): {count} ({count/max(stats['total_boxes'],1)*100:.1f}%)")
        report.append("")

        # 边界框大小分布
        if stats['box_size_distribution']:
            areas = np.array(stats['box_size_distribution'])
            report.append("## 边界框大小分布")
            report.append(f"  最小面积: {areas.min():.4f}")
            report.append(f"  最大面积: {areas.max():.4f}")
            report.append(f"  平均面积: {areas.mean():.4f}")
            report.append(f"  中位数面积: {np.median(areas):.4f}")
            report.append("")

        # 问题汇总
        if stats['issues_summary']:
            report.append("## 问题汇总")
            for issue_type, count in sorted(stats['issues_summary'].items(), key=lambda x: x[1], reverse=True):
                report.append(f"  {issue_type}: {count}")
            report.append("")

        # 质量评分
        quality_score = (stats['valid_boxes'] / max(stats['total_boxes'], 1)) * 100
        report.append("## 质量评分")
        report.append(f"整体质量分数: {quality_score:.2f}/100")

        if quality_score >= 90:
            report.append("评级: 优秀 ✓")
        elif quality_score >= 75:
            report.append("评级: 良好")
        elif quality_score >= 60:
            report.append("评级: 及格")
        else:
            report.append("评级: 需要改进")

        report.append("")
        report.append("=" * 60)

        # 保存报告
        report_text = '\n'.join(report)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(report_text)

        return report_text

    def visualize_quality(self, stats, output_dir):
        """
        可视化质量统计

        Args:
            stats: 统计信息
            output_dir: 输出目录
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. 类别分布饼图
        if stats['class_distribution']:
            plt.figure(figsize=(8, 6))
            labels = [f"类别{k} ({'person' if k==0 else 'vehicle'})" for k in stats['class_distribution'].keys()]
            sizes = list(stats['class_distribution'].values())
            plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
            plt.title('类别分布')
            plt.savefig(output_dir / 'class_distribution.png', dpi=150, bbox_inches='tight')
            plt.close()

        # 2. 边界框大小分布直方图
        if stats['box_size_distribution']:
            plt.figure(figsize=(10, 6))
            plt.hist(stats['box_size_distribution'], bins=50, edgecolor='black')
            plt.xlabel('边界框面积（归一化）')
            plt.ylabel('数量')
            plt.title('边界框大小分布')
            plt.grid(True, alpha=0.3)
            plt.savefig(output_dir / 'box_size_distribution.png', dpi=150, bbox_inches='tight')
            plt.close()


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='标注质量检查工具')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--label_dir', type=str, required=True, help='标注目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')

    args = parser.parse_args()

    checker = QualityChecker()

    # 检查质量
    stats = checker.check_dataset_quality(args.image_dir, args.label_dir)

    # 生成报告
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checker.generate_report(stats, output_dir / 'quality_report.txt')
    checker.visualize_quality(stats, output_dir)

    print(f"\n报告已保存到: {output_dir}")


if __name__ == '__main__':
    main()
