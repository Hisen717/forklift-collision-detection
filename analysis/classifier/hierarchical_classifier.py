"""
层次化碰撞原因分类器
先分8大类，再分24子类
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import sys
sys.path.append('..')
from ..taxonomy.collision_taxonomy import CollisionCategory, CollisionTaxonomy


class HierarchicalCollisionClassifier(nn.Module):
    """
    层次化分类器：先预测8个主类别，再预测24个子类别
    使用层次化损失函数联合优化
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_categories: int = 8,
        num_subcategories: int = 24,
        dropout: float = 0.3
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_categories = num_categories
        self.num_subcategories = num_subcategories

        # 共享特征提取层
        self.shared_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 主类别分类头
        self.category_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_categories)
        )

        # 子类别分类头（每个主类别一个分支）
        self.subcategory_heads = nn.ModuleDict()

        # 根据分类体系构建子类别映射
        self.category_to_subcats = self._build_category_mapping()

        for cat_idx, subcat_indices in self.category_to_subcats.items():
            num_subcat = len(subcat_indices)
            self.subcategory_heads[str(cat_idx)] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_subcat)
            )

        # 全局子类别分类头（用于多标签预测）
        self.global_subcategory_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_subcategories)
        )

    def _build_category_mapping(self) -> Dict[int, list]:
        """构建主类别到子类别的映射"""
        category_list = list(CollisionCategory)
        mapping = {}

        all_subcats = list(CollisionTaxonomy.SUBCATEGORIES.keys())

        for cat_idx, category in enumerate(category_list):
            subcats = CollisionTaxonomy.get_by_category(category)
            subcat_codes = [s.code for s in subcats]
            # 获取子类别在全局列表中的索引
            subcat_indices = [all_subcats.index(code) for code in subcat_codes]
            mapping[cat_idx] = subcat_indices

        return mapping

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入特征 [batch_size, input_dim]
            return_features: 是否返回中间特征

        Returns:
            包含预测结果的字典
        """
        # 共享特征提取
        features = self.shared_encoder(x)

        # 主类别预测
        category_logits = self.category_head(features)
        category_probs = F.softmax(category_logits, dim=-1)

        # 全局子类别预测（多标签）
        global_subcat_logits = self.global_subcategory_head(features)
        global_subcat_probs = torch.sigmoid(global_subcat_logits)

        # 层次化子类别预测
        hierarchical_subcat_probs = torch.zeros_like(global_subcat_probs)

        for cat_idx, subcat_indices in self.category_to_subcats.items():
            # 获取该主类别的子类别预测
            subcat_logits = self.subcategory_heads[str(cat_idx)](features)
            subcat_probs = F.softmax(subcat_logits, dim=-1)

            # 加权到全局子类别概率
            cat_weight = category_probs[:, cat_idx:cat_idx+1]
            for local_idx, global_idx in enumerate(subcat_indices):
                hierarchical_subcat_probs[:, global_idx] = (
                    cat_weight.squeeze() * subcat_probs[:, local_idx]
                )

        output = {
            'category_logits': category_logits,
            'category_probs': category_probs,
            'global_subcat_logits': global_subcat_logits,
            'global_subcat_probs': global_subcat_probs,
            'hierarchical_subcat_probs': hierarchical_subcat_probs,
        }

        if return_features:
            output['features'] = features

        return output

    def predict_top_k(
        self,
        x: torch.Tensor,
        k: int = 3,
        use_hierarchical: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        预测Top-K碰撞原因

        Args:
            x: 输入特征
            k: 返回前k个原因
            use_hierarchical: 是否使用层次化预测

        Returns:
            top_k_indices: Top-K子类别索引
            top_k_probs: Top-K概率
            category_probs: 主类别概率
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)

            if use_hierarchical:
                subcat_probs = output['hierarchical_subcat_probs']
            else:
                subcat_probs = output['global_subcat_probs']

            top_k_probs, top_k_indices = torch.topk(subcat_probs, k, dim=-1)

        return top_k_indices, top_k_probs, output['category_probs']

    def get_subcategory_names(self, indices: torch.Tensor) -> list:
        """将子类别索引转换为名称"""
        all_subcats = list(CollisionTaxonomy.SUBCATEGORIES.keys())
        names = []
        for idx in indices.cpu().numpy():
            code = all_subcats[idx]
            subcat = CollisionTaxonomy.get_subcategory(code)
            names.append(f"{code}: {subcat.name}")
        return names
