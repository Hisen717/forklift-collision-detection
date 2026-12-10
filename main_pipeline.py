"""
端到端碰撞分析集成脚本
整合检测、时序分析、分类、根因分析和风险评估模块
"""
import sys
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from typing import Dict, List, Optional
import json
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config_manager import get_config
from analysis.detection.yolo_detector import YOLODetector
from analysis.temporal.inference import TemporalCausalInference
from analysis.classifier.inference import CollisionClassifierInference
from analysis.root_cause.rule_engine import RuleEngine
from analysis.risk_assessment.risk_model import RiskModel


class CollisionAnalysisPipeline:
    """碰撞分析端到端流水线"""

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化流水线

        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config = get_config(config_path)

        # 初始化各模块
        print("正在初始化检测模块...")
        self.detector = self._init_detector()

        print("正在初始化时序分析模块...")
        self.temporal_analyzer = self._init_temporal_analyzer()

        print("正在初始化分类器...")
        self.classifier = self._init_classifier()

        print("正在初始化根因分析引擎...")
        self.rule_engine = RuleEngine()

        print("正在初始化风险评估模型...")
        self.risk_model = RiskModel()

        print("所有模块初始化完成！")

    def _init_detector(self) -> YOLODetector:
        """初始化YOLO检测器"""
        model_path = self.config.get_model_path('yolo')
        conf_threshold = self.config.get('models.yolo.conf_threshold', 0.25)
        device = self.config.get('models.yolo.device', 'cuda')

        return YOLODetector(
            model_path=str(model_path),
            conf_threshold=conf_threshold,
            device=device
        )

    def _init_temporal_analyzer(self) -> Optional[TemporalCausalInference]:
        """初始化时序分析器"""
        try:
            model_path = self.config.get_model_path('temporal')
            device = self.config.get('models.temporal.device', 'cuda')

            if not model_path.exists():
                print(f"警告: 时序模型不存在: {model_path}")
                return None

            return TemporalCausalInference(
                model_path=str(model_path),
                device=device
            )
        except Exception as e:
            print(f"警告: 时序分析器初始化失败: {e}")
            return None

    def _init_classifier(self) -> Optional[CollisionClassifierInference]:
        """初始化分类器"""
        try:
            model_path = self.config.get_model_path('classifier')
            device = self.config.get('models.classifier.device', 'cuda')

            if not model_path.exists():
                print(f"警告: 分类器模型不存在: {model_path}")
                return None

            # 加载模型
            checkpoint = torch.load(model_path, map_location=device)
            model = checkpoint['model']  # 假设checkpoint包含模型

            return CollisionClassifierInference(
                model=model,
                device=device
            )
        except Exception as e:
            print(f"警告: 分类器初始化失败: {e}")
            return None

    def analyze_video(self, video_path: str, output_dir: Optional[str] = None) -> Dict:
        """
        分析单个视频

        Args:
            video_path: 视频路径
            output_dir: 输出目录

        Returns:
            分析结果字典
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        # 创建输出目录
        if output_dir is None:
            output_dir = self.config.get_output_dir() / video_path.stem
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"正在分析视频: {video_path.name}")
        print(f"{'='*60}\n")

        # 步骤1: 视频检测
        print("步骤 1/5: 目标检测...")
        detections, frames = self._detect_objects(str(video_path))

        # 步骤2: 时序分析
        print("步骤 2/5: 时序因果分析...")
        temporal_result = self._analyze_temporal(detections, frames, output_dir)

        # 步骤3: 碰撞原因分类
        print("步骤 3/5: 碰撞原因分类...")
        classification_result = self._classify_collision(detections, temporal_result)

        # 步骤4: 规则引擎分析
        print("步骤 4/5: 规则引擎根因分析...")
        rule_result = self._analyze_with_rules(detections, temporal_result)

        # 步骤5: 风险评估
        print("步骤 5/5: 风险评估...")
        risk_result = self._assess_risk(detections, classification_result, temporal_result)

        # 整合结果
        result = {
            'video_name': video_path.name,
            'video_path': str(video_path),
            'timestamp': datetime.now().isoformat(),
            'detection': {
                'total_frames': len(frames),
                'detections_per_frame': len(detections),
                'detected_objects': self._summarize_detections(detections)
            },
            'temporal_analysis': temporal_result,
            'classification': classification_result,
            'rule_engine': rule_result,
            'risk_assessment': risk_result
        }

        # 保存结果
        result_path = output_dir / 'analysis_result.json'
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"\n分析完成！结果已保存到: {result_path}")

        # 生成可视化报告
        self._generate_report(result, output_dir)

        return result

    def _detect_objects(self, video_path: str) -> tuple:
        """目标检测"""
        cap = cv2.VideoCapture(video_path)

        frames = []
        all_detections = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 检测
            detections = self.detector.detect(frame)

            frames.append(frame)
            all_detections.append({
                'frame_idx': frame_idx,
                'detections': detections
            })

            frame_idx += 1

            if frame_idx % 30 == 0:
                print(f"  已处理 {frame_idx} 帧...")

        cap.release()
        print(f"  检测完成，共 {frame_idx} 帧")

        return all_detections, frames

    def _analyze_temporal(self, detections: List[Dict], frames: List, output_dir: Path) -> Optional[Dict]:
        """时序分析"""
        if self.temporal_analyzer is None:
            print("  跳过时序分析（模型未加载）")
            return None

        # 提取时序特征
        sequence_length = self.config.get('temporal.sequence_length', 16)
        stride = self.config.get('temporal.stride', 4)

        # 简化：使用检测特征作为时序输入
        temporal_features = []
        for det_info in detections:
            frame_feat = np.zeros(128)  # 占位特征
            if det_info['detections']:
                # 简单特征：检测数量、平均置信度等
                frame_feat[0] = len(det_info['detections'])
                frame_feat[1] = np.mean([d['confidence'] for d in det_info['detections']])
            temporal_features.append(frame_feat)

        if len(temporal_features) < sequence_length:
            print("  视频帧数不足，跳过时序分析")
            return None

        # 取中间段进行分析
        mid_idx = len(temporal_features) // 2
        start_idx = max(0, mid_idx - sequence_length // 2)
        end_idx = start_idx + sequence_length

        sequence = np.array(temporal_features[start_idx:end_idx])

        # 时序分析
        temporal_dir = output_dir / 'temporal'
        result = self.temporal_analyzer.analyze_sequence(
            sequence,
            visualize=True,
            save_dir=str(temporal_dir)
        )

        print(f"  风险评分: {result['risk_score']:.3f}")

        return result

    def _classify_collision(self, detections: List[Dict], temporal_result: Optional[Dict]) -> Optional[Dict]:
        """碰撞原因分类"""
        if self.classifier is None:
            print("  跳过分类（模型未加载）")
            return None

        # 构建特征向量
        features = self._build_classification_features(detections, temporal_result)

        # 分类
        top_k = self.config.get('classifier.top_k', 3)
        results = self.classifier.predict(
            torch.FloatTensor([features]),
            top_k=top_k
        )

        result = results[0]
        primary = result['primary_cause']
        print(f"  主要原因: {primary['name']} (置信度: {primary['probability']:.2%})")

        return result

    def _build_classification_features(self, detections: List[Dict], temporal_result: Optional[Dict]) -> np.ndarray:
        """构建分类特征"""
        features = np.zeros(512)

        # 检测统计特征
        total_detections = sum(len(d['detections']) for d in detections)
        features[0] = total_detections / len(detections) if detections else 0

        # 对象类型统计
        obj_counts = {'forklift': 0, 'person': 0, 'shelf': 0, 'cargo': 0}
        for det_info in detections:
            for det in det_info['detections']:
                obj_type = det['class_name']
                if obj_type in obj_counts:
                    obj_counts[obj_type] += 1

        features[1] = obj_counts['forklift']
        features[2] = obj_counts['person']
        features[3] = obj_counts['shelf']
        features[4] = obj_counts['cargo']

        # 时序特征
        if temporal_result:
            features[5] = temporal_result['risk_score']
            if temporal_result.get('causal_factors'):
                causal_factors = temporal_result['causal_factors'][:10]
                features[6:6+len(causal_factors)] = causal_factors

        return features

    def _analyze_with_rules(self, detections: List[Dict], temporal_result: Optional[Dict]) -> Dict:
        """规则引擎分析"""
        # 构建模拟数据
        from analysis.root_cause.rule_engine import RuleEngine

        class MockFusedData:
            def __init__(self):
                self.timestamp = datetime.now()
                self.event_id = f"EVENT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
                self.detected_objects = []
                self.speed = 15.0  # 模拟速度
                self.acceleration = -2.0
                self.position = None
                self.heading = None
                self.load_weight = 1800
                self.fork_height = 1.5
                self.tilt_angle = 3.0
                self.environment = None
                self.collision_probability = temporal_result['risk_score'] if temporal_result else 0.5
                self.risk_level = "medium"
                self.contributing_factors = []
                self.data_completeness = 0.8
                self.fusion_confidence = 0.75

        mock_data = MockFusedData()

        # 填充检测对象
        if detections:
            for det_info in detections[:10]:  # 取前10帧
                for det in det_info['detections']:
                    mock_data.detected_objects.append({
                        'type': det['class_name'],
                        'distance': 2.5,  # 模拟距离
                        'position': 'front'
                    })

        # 规则评估
        triggered = self.rule_engine.get_triggered_rules(mock_data)
        primary = self.rule_engine.get_primary_cause(mock_data)

        result = {
            'triggered_rules': [
                {
                    'rule_id': r.rule_id,
                    'rule_name': r.rule_name,
                    'cause_code': r.cause_code,
                    'confidence': r.confidence,
                    'message': r.message,
                    'priority': r.priority.name
                }
                for r in triggered
            ],
            'primary_cause': {
                'rule_id': primary.rule_id,
                'rule_name': primary.rule_name,
                'cause_code': primary.cause_code,
                'confidence': primary.confidence
            } if primary else None
        }

        if primary:
            print(f"  主要原因: {primary.cause_code} - {primary.rule_name}")

        return result

    def _assess_risk(self, detections: List[Dict], classification: Optional[Dict], temporal: Optional[Dict]) -> Dict:
        """风险评估"""
        # 构建碰撞数据
        collision_data = {
            'event_id': f"COL-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            'detected_objects': [],
            'speed': 15.0,
            'acceleration': -2.0,
            'load_weight': 1800,
            'fork_height': 1.5,
            'tilt_angle': 3.0,
            'collision_probability': temporal['risk_score'] if temporal else 0.5,
            'location_type': 'warehouse',
            'time_of_day': 'morning',
            'severity': 'moderate',
            'injury_count': 0,
            'preventable': True,
            'primary_cause_code': classification['primary_cause']['code'] if classification else 'UNKNOWN'
        }

        # 添加检测对象
        if detections:
            for det_info in detections[:5]:
                for det in det_info['detections']:
                    collision_data['detected_objects'].append({
                        'type': det['class_name'],
                        'distance': 2.5
                    })

        # 风险评估
        assessment = self.risk_model.assess_risk(
            collision_data['event_id'],
            collision_data
        )

        result = {
            'overall_risk_level': assessment.overall_risk_level.name,
            'overall_risk_score': assessment.overall_risk_score,
            'mitigation_priority': assessment.mitigation_priority,
            'estimated_cost': assessment.estimated_cost,
            'probability_of_recurrence': assessment.probability_of_recurrence,
            'risk_scores': [
                {
                    'category': score.category.value,
                    'score': score.score,
                    'weight': score.weight,
                    'description': score.description
                }
                for score in assessment.risk_scores
            ],
            'recommendations': assessment.recommendations
        }

        print(f"  风险等级: {assessment.overall_risk_level.name}")
        print(f"  风险评分: {assessment.overall_risk_score:.1f}/100")

        return result

    def _summarize_detections(self, detections: List[Dict]) -> Dict:
        """汇总检测结果"""
        obj_counts = {'forklift': 0, 'person': 0, 'shelf': 0, 'cargo': 0}
        total_detections = 0

        for det_info in detections:
            for det in det_info['detections']:
                total_detections += 1
                obj_type = det['class_name']
                if obj_type in obj_counts:
                    obj_counts[obj_type] += 1

        return {
            'total': total_detections,
            'by_type': obj_counts
        }

    def _generate_report(self, result: Dict, output_dir: Path):
        """生成文本报告"""
        report_path = output_dir / 'report.txt'

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("叉车碰撞分析报告\n")
            f.write("="*60 + "\n\n")

            f.write(f"视频: {result['video_name']}\n")
            f.write(f"分析时间: {result['timestamp']}\n\n")

            # 检测结果
            f.write("1. 目标检测结果\n")
            f.write("-"*60 + "\n")
            det = result['detection']
            f.write(f"总帧数: {det['total_frames']}\n")
            f.write(f"检测到的对象:\n")
            for obj_type, count in det['detected_objects']['by_type'].items():
                f.write(f"  - {obj_type}: {count}\n")
            f.write("\n")

            # 时序分析
            if result['temporal_analysis']:
                f.write("2. 时序因果分析\n")
                f.write("-"*60 + "\n")
                temp = result['temporal_analysis']
                f.write(f"风险评分: {temp['risk_score']:.3f}\n")
                f.write(f"检测到的事件数: {len(temp['events'])}\n")
                f.write("\n")

            # 分类结果
            if result['classification']:
                f.write("3. 碰撞原因分类\n")
                f.write("-"*60 + "\n")
                cls = result['classification']
                primary = cls['primary_cause']
                f.write(f"主要原因: {primary['name']}\n")
                f.write(f"置信度: {primary['probability']:.2%}\n")
                f.write(f"描述: {primary['description']}\n")
                f.write("\n")

            # 风险评估
            f.write("4. 风险评估\n")
            f.write("-"*60 + "\n")
            risk = result['risk_assessment']
            f.write(f"风险等级: {risk['overall_risk_level']}\n")
            f.write(f"风险评分: {risk['overall_risk_score']:.1f}/100\n")
            f.write(f"缓解优先级: {risk['mitigation_priority']}\n")
            if risk['estimated_cost']:
                f.write(f"预估损失: ¥{risk['estimated_cost']:,.0f}\n")
            f.write("\n建议措施:\n")
            for i, rec in enumerate(risk['recommendations'], 1):
                f.write(f"  {i}. {rec}\n")

        print(f"  报告已保存到: {report_path}")

    def batch_analyze(self, video_dir: Optional[str] = None):
        """批量分析视频"""
        if video_dir is None:
            video_dir = self.config.get_video_dir()
        else:
            video_dir = Path(video_dir)

        # 查找所有视频文件
        video_files = list(video_dir.glob('*.mp4')) + list(video_dir.glob('*.avi'))

        if not video_files:
            print(f"未找到视频文件: {video_dir}")
            return

        print(f"找到 {len(video_files)} 个视频文件")

        results = []
        for i, video_path in enumerate(video_files, 1):
            print(f"\n处理视频 {i}/{len(video_files)}: {video_path.name}")
            try:
                result = self.analyze_video(str(video_path))
                results.append(result)
            except Exception as e:
                print(f"错误: {e}")
                continue

        # 保存汇总结果
        summary_path = self.config.get_output_dir() / 'batch_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n批量分析完成！汇总结果已保存到: {summary_path}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='叉车碰撞分析系统')
    parser.add_argument('--video', type=str, help='视频文件路径')
    parser.add_argument('--video-dir', type=str, help='视频目录路径（批量处理）')
    parser.add_argument('--output', type=str, help='输出目录')
    parser.add_argument('--config', type=str, help='配置文件路径')

    args = parser.parse_args()

    # 初始化流水线
    pipeline = CollisionAnalysisPipeline(config_path=args.config)

    # 分析视频
    if args.video:
        pipeline.analyze_video(args.video, args.output)
    elif args.video_dir:
        pipeline.batch_analyze(args.video_dir)
    else:
        # 默认批量处理
        pipeline.batch_analyze()


if __name__ == '__main__':
    main()
