"""
混淆矩阵分析和可视化
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from typing import List, Dict, Optional
import sys
sys.path.append('..')
from ..taxonomy.collision_taxonomy import CollisionTaxonomy


class ConfusionMatrixAnalyzer:
    """
    混淆矩阵分析器
    用于分析分类器的预测错误模式
    """

    def __init__(self, class_names: Optional[List[str]] = None):
        if class_names is None:
            self.class_names = list(CollisionTaxonomy.SUBCATEGORIES.keys())
        else:
            self.class_names = class_names

        self.num_classes = len(self.class_names)

    def compute_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        normalize: Optional[str] = None
    ) -> np.ndarray:
        """
        计算混淆矩阵

        Args:
            y_true: 真实标签 [N]
            y_pred: 预测标签 [N]
            normalize: 归一化方式 ['true', 'pred', 'all', None]

        Returns:
            混淆矩阵
        """
        cm = confusion_matrix(y_true, y_pred, labels=range(self.num_classes))

        if normalize == 'true':
            cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        elif normalize == 'pred':
            cm = cm.astype('float') / cm.sum(axis=0, keepdims=True)
        elif normalize == 'all':
            cm = cm.astype('float') / cm.sum()

        return cm

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: Optional[str] = None,
        figsize: tuple = (20, 18),
        cmap: str = 'Blues',
        show_values: bool = True
    ):
        """
        绘制混淆矩阵

        Args:
            cm: 混淆矩阵
            save_path: 保存路径
            figsize: 图像大小
            cmap: 颜色映射
            show_values: 是否显示数值
        """
        plt.figure(figsize=figsize)

        # 使用seaborn绘制热图
        sns.heatmap(
            cm,
            annot=show_values,
            fmt='.2f' if cm.dtype == float else 'd',
            cmap=cmap,
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count' if cm.dtype == int else 'Proportion'}
        )

        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")

        plt.show()

    def analyze_errors(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        top_k: int = 10
    ) -> Dict:
        """
        分析最常见的分类错误

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            top_k: 返回前k个最常见错误

        Returns:
            错误分析字典
        """
        cm = self.compute_confusion_matrix(y_true, y_pred)

        # 找出最常见的错误（非对角线元素）
        errors = []
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                if i != j and cm[i, j] > 0:
                    errors.append({
                        'true_class': self.class_names[i],
                        'predicted_class': self.class_names[j],
                        'count': int(cm[i, j]),
                        'true_idx': i,
                        'pred_idx': j
                    })

        # 按错误数量排序
        errors.sort(key=lambda x: x['count'], reverse=True)

        # 计算每个类别的准确率
        class_accuracies = {}
        for i in range(self.num_classes):
            total = cm[i, :].sum()
            correct = cm[i, i]
            accuracy = correct / total if total > 0 else 0
            class_accuracies[self.class_names[i]] = float(accuracy)

        return {
            'top_errors': errors[:top_k],
            'class_accuracies': class_accuracies,
            'total_errors': sum(e['count'] for e in errors),
            'overall_accuracy': np.trace(cm) / cm.sum()
        }

    def generate_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> str:
        """
        生成分类报告

        Args:
            y_true: 真实标签
            y_pred: 预测标签

        Returns:
            分类报告字符串
        """
        report = classification_report(
            y_true,
            y_pred,
            labels=range(self.num_classes),
            target_names=self.class_names,
            digits=4
        )
        return report

    def plot_per_class_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        绘制每个类别的性能指标

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            save_path: 保存路径
        """
        from sklearn.metrics import precision_recall_fscore_support

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=range(self.num_classes),
            zero_division=0
        )

        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Precision
        axes[0, 0].barh(self.class_names, precision, color='skyblue')
        axes[0, 0].set_xlabel('Precision')
        axes[0, 0].set_title('Precision per Class')
        axes[0, 0].set_xlim([0, 1])

        # Recall
        axes[0, 1].barh(self.class_names, recall, color='lightcoral')
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_title('Recall per Class')
        axes[0, 1].set_xlim([0, 1])

        # F1 Score
        axes[1, 0].barh(self.class_names, f1, color='lightgreen')
        axes[1, 0].set_xlabel('F1 Score')
        axes[1, 0].set_title('F1 Score per Class')
        axes[1, 0].set_xlim([0, 1])

        # Support
        axes[1, 1].barh(self.class_names, support, color='plum')
        axes[1, 1].set_xlabel('Support (Number of Samples)')
        axes[1, 1].set_title('Support per Class')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Per-class metrics saved to {save_path}")

        plt.show()

    def identify_confused_pairs(
        self,
        cm: np.ndarray,
        threshold: float = 0.1
    ) -> List[Dict]:
        """
        识别容易混淆的类别对

        Args:
            cm: 归一化的混淆矩阵
            threshold: 混淆阈值

        Returns:
            混淆类别对列表
        """
        confused_pairs = []

        for i in range(self.num_classes):
            for j in range(i + 1, self.num_classes):
                # 双向混淆率
                confusion_ij = cm[i, j]
                confusion_ji = cm[j, i]

                if confusion_ij > threshold or confusion_ji > threshold:
                    confused_pairs.append({
                        'class_1': self.class_names[i],
                        'class_2': self.class_names[j],
                        'confusion_1_to_2': float(confusion_ij),
                        'confusion_2_to_1': float(confusion_ji),
                        'avg_confusion': float((confusion_ij + confusion_ji) / 2)
                    })

        # 按平均混淆率排序
        confused_pairs.sort(key=lambda x: x['avg_confusion'], reverse=True)

        return confused_pairs

    def plot_category_confusion(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        绘制主类别级别的混淆矩阵

        Args:
            y_true: 真实子类别标签
            y_pred: 预测子类别标签
            save_path: 保存路径
        """
        # 将子类别映射到主类别
        def subcat_to_category(subcat_idx):
            code = self.class_names[subcat_idx]
            subcat = CollisionTaxonomy.get_subcategory(code)
            return subcat.category.value

        y_true_cat = np.array([subcat_to_category(idx) for idx in y_true])
        y_pred_cat = np.array([subcat_to_category(idx) for idx in y_pred])

        # 获取主类别名称
        from taxonomy.collision_taxonomy import CollisionCategory
        category_names = [cat.value for cat in CollisionCategory]

        # 计算主类别混淆矩阵
        cm_cat = confusion_matrix(
            y_true_cat,
            y_pred_cat,
            labels=category_names
        )

        # 归一化
        cm_cat_norm = cm_cat.astype('float') / cm_cat.sum(axis=1, keepdims=True)

        # 绘制
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm_cat_norm,
            annot=True,
            fmt='.2f',
            cmap='YlOrRd',
            xticklabels=category_names,
            yticklabels=category_names,
            cbar_kws={'label': 'Proportion'}
        )

        plt.xlabel('Predicted Category', fontsize=12)
        plt.ylabel('True Category', fontsize=12)
        plt.title('Category-Level Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Category confusion matrix saved to {save_path}")

        plt.show()
