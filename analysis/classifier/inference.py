"""
分类器推理模块
用于生产环境的快速推理
"""
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np
import sys
sys.path.append('..')
from ..taxonomy.collision_taxonomy import CollisionTaxonomy, CollisionCategory


class CollisionClassifierInference:
    """
    碰撞原因分类器推理引擎
    支持批量推理、Top-K预测、置信度校准
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        temperature_scaling: Optional[nn.Module] = None
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.temperature_scaling = temperature_scaling

        # 加载分类体系
        self.subcategory_codes = list(CollisionTaxonomy.SUBCATEGORIES.keys())
        self.category_names = [cat.value for cat in CollisionCategory]

    @torch.no_grad()
    def predict(
        self,
        features: torch.Tensor,
        top_k: int = 3,
        return_all_probs: bool = False
    ) -> List[Dict]:
        """
        预测碰撞原因

        Args:
            features: 输入特征 [batch_size, feature_dim]
            top_k: 返回前k个原因
            return_all_probs: 是否返回所有类别的概率

        Returns:
            预测结果列表
        """
        if not isinstance(features, torch.Tensor):
            features = torch.tensor(features, dtype=torch.float32)

        features = features.to(self.device)

        # 前向传播
        outputs = self.model(features)

        # 获取子类别概率
        if 'hierarchical_subcat_probs' in outputs:
            subcat_probs = outputs['hierarchical_subcat_probs']
        elif 'global_subcat_probs' in outputs:
            subcat_probs = outputs['global_subcat_probs']
        elif 'probs' in outputs:
            subcat_probs = outputs['probs']
        else:
            raise ValueError("Model output must contain probability predictions")

        # 获取主类别概率
        category_probs = outputs.get('category_probs', None)

        # 应用温度缩放（如果有）
        if self.temperature_scaling is not None and 'category_logits' in outputs:
            category_probs = self.temperature_scaling(outputs['category_logits'])

        # 批量处理
        results = []
        for i in range(features.size(0)):
            result = self._process_single_prediction(
                subcat_probs[i],
                category_probs[i] if category_probs is not None else None,
                top_k,
                return_all_probs
            )
            results.append(result)

        return results

    def _process_single_prediction(
        self,
        subcat_probs: torch.Tensor,
        category_probs: Optional[torch.Tensor],
        top_k: int,
        return_all_probs: bool
    ) -> Dict:
        """
        处理单个样本的预测

        Args:
            subcat_probs: 子类别概率 [num_subcategories]
            category_probs: 主类别概率 [num_categories]
            top_k: 返回前k个原因
            return_all_probs: 是否返回所有概率

        Returns:
            预测结果字典
        """
        # 获取Top-K子类别
        top_k_probs, top_k_indices = torch.topk(subcat_probs, min(top_k, len(subcat_probs)))

        top_k_results = []
        for idx, prob in zip(top_k_indices.cpu().numpy(), top_k_probs.cpu().numpy()):
            code = self.subcategory_codes[idx]
            subcat = CollisionTaxonomy.get_subcategory(code)

            top_k_results.append({
                'code': code,
                'name': subcat.name,
                'category': subcat.category.value,
                'probability': float(prob),
                'severity_weight': subcat.severity_weight,
                'description': subcat.description,
                'prevention_measures': subcat.prevention_measures
            })

        result = {
            'top_k_causes': top_k_results,
            'primary_cause': top_k_results[0] if top_k_results else None
        }

        # 添加主类别预测
        if category_probs is not None:
            top_cat_prob, top_cat_idx = torch.max(category_probs, dim=0)
            result['primary_category'] = {
                'name': self.category_names[top_cat_idx.item()],
                'probability': float(top_cat_prob.item())
            }

            # 所有主类别概率
            result['category_distribution'] = {
                self.category_names[i]: float(category_probs[i].item())
                for i in range(len(self.category_names))
            }

        # 返回所有子类别概率（可选）
        if return_all_probs:
            result['all_subcategory_probs'] = {
                code: float(subcat_probs[i].item())
                for i, code in enumerate(self.subcategory_codes)
            }

        return result

    def predict_with_confidence(
        self,
        features: torch.Tensor,
        confidence_threshold: float = 0.5
    ) -> List[Dict]:
        """
        基于置信度阈值的预测

        Args:
            features: 输入特征
            confidence_threshold: 置信度阈值

        Returns:
            高置信度的预测结果
        """
        results = self.predict(features, top_k=5, return_all_probs=False)

        filtered_results = []
        for result in results:
            # 过滤低置信度的预测
            high_conf_causes = [
                cause for cause in result['top_k_causes']
                if cause['probability'] >= confidence_threshold
            ]

            if high_conf_causes:
                filtered_result = result.copy()
                filtered_result['top_k_causes'] = high_conf_causes
                filtered_result['primary_cause'] = high_conf_causes[0]
                filtered_result['confidence_level'] = 'high'
            else:
                # 如果没有高置信度预测，返回最高的但标记为低置信度
                filtered_result = result.copy()
                filtered_result['confidence_level'] = 'low'

            filtered_results.append(filtered_result)

        return filtered_results

    def batch_predict(
        self,
        features_list: List[np.ndarray],
        batch_size: int = 32,
        top_k: int = 3
    ) -> List[Dict]:
        """
        批量预测（用于大规模推理）

        Args:
            features_list: 特征列表
            batch_size: 批量大小
            top_k: 返回前k个原因

        Returns:
            预测结果列表
        """
        all_results = []

        for i in range(0, len(features_list), batch_size):
            batch_features = features_list[i:i + batch_size]
            batch_tensor = torch.tensor(np.array(batch_features), dtype=torch.float32)

            batch_results = self.predict(batch_tensor, top_k=top_k)
            all_results.extend(batch_results)

        return all_results

    def explain_prediction(self, result: Dict) -> str:
        """
        生成预测的文字解释

        Args:
            result: 预测结果字典

        Returns:
            文字解释
        """
        explanation = []

        # 主要原因
        primary = result['primary_cause']
        explanation.append(f"主要碰撞原因: {primary['name']} ({primary['code']})")
        explanation.append(f"置信度: {primary['probability']:.2%}")
        explanation.append(f"严重程度: {primary['severity_weight']:.2f}/1.0")
        explanation.append(f"描述: {primary['description']}")

        # 其他可能原因
        if len(result['top_k_causes']) > 1:
            explanation.append("\n其他可能原因:")
            for i, cause in enumerate(result['top_k_causes'][1:], 2):
                explanation.append(f"  {i}. {cause['name']} (置信度: {cause['probability']:.2%})")

        # 主类别
        if 'primary_category' in result:
            cat = result['primary_category']
            explanation.append(f"\n主要类别: {cat['name']} (置信度: {cat['probability']:.2%})")

        # 预防措施
        explanation.append("\n建议预防措施:")
        for i, measure in enumerate(primary['prevention_measures'], 1):
            explanation.append(f"  {i}. {measure}")

        return "\n".join(explanation)

    def get_risk_assessment(self, result: Dict) -> Dict:
        """
        基于预测结果进行风险评估

        Args:
            result: 预测结果字典

        Returns:
            风险评估字典
        """
        primary = result['primary_cause']

        # 计算综合风险分数
        risk_score = primary['probability'] * primary['severity_weight']

        # 风险等级
        if risk_score >= 0.7:
            risk_level = 'critical'
            risk_color = 'red'
        elif risk_score >= 0.5:
            risk_level = 'high'
            risk_color = 'orange'
        elif risk_score >= 0.3:
            risk_level = 'medium'
            risk_color = 'yellow'
        else:
            risk_level = 'low'
            risk_color = 'green'

        return {
            'risk_score': float(risk_score),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'primary_cause': primary['name'],
            'severity_weight': primary['severity_weight'],
            'confidence': primary['probability'],
            'recommended_actions': primary['prevention_measures'][:3]  # Top 3措施
        }
