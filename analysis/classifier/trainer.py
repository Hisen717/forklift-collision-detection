"""
分类器训练模块
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Callable
import numpy as np
from tqdm import tqdm
import os
import json
from .losses import CombinedLoss
from .calibration import TemperatureScaling, CalibrationMetrics


class ClassifierTrainer:
    """
    分类器训练器
    支持训练、验证、早停、学习率调度等
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = 'cuda',
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        use_calibration: bool = True
    ):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.use_calibration = use_calibration

        if use_calibration:
            self.temperature_scaling = TemperatureScaling()

        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []
        self.best_val_loss = float('inf')
        self.best_model_state = None

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器
            epoch: 当前epoch

        Returns:
            训练指标字典
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")

        for batch in pbar:
            # 处理不同的数据格式
            if isinstance(batch, dict):
                # 字典格式
                inputs = batch['features'].to(self.device)
                targets = {
                    'category': batch['category'].to(self.device),
                    'subcategory': batch['subcategory'].to(self.device)
                }
            else:
                # 元组格式: (video, label, info)
                video, label, info = batch
                inputs = video.to(self.device)
                # 将标签转换为类别 (0=正常, 1=碰撞)
                if isinstance(label, (list, tuple)):
                    label = torch.tensor(label)
                label = label.to(self.device)
                targets = {
                    'category': label,
                    'subcategory': label  # 暂时使用相同标签
                }

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(inputs)

            # 计算损失
            if isinstance(self.criterion, CombinedLoss):
                loss_dict = self.criterion(outputs, targets)
                loss = loss_dict['total_loss']
            else:
                loss = self.criterion(outputs['global_subcat_logits'], targets['subcategory'])

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # 记录
            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': loss.item()})

        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)

        return {'train_loss': avg_loss}

    def validate(
        self,
        val_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        验证模型

        Args:
            val_loader: 验证数据加载器
            epoch: 当前epoch

        Returns:
            验证指标字典
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        all_preds = []
        all_targets = []
        all_logits = []

        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")

        with torch.no_grad():
            for batch in pbar:
                # 处理不同的数据格式
                if isinstance(batch, dict):
                    # 字典格式
                    inputs = batch['features'].to(self.device)
                    targets = {
                        'category': batch['category'].to(self.device),
                        'subcategory': batch['subcategory'].to(self.device)
                    }
                else:
                    # 元组格式: (video, label, info)
                    video, label, info = batch
                    inputs = video.to(self.device)
                    if isinstance(label, (list, tuple)):
                        label = torch.tensor(label)
                    label = label.to(self.device)
                    targets = {
                        'category': label,
                        'subcategory': label
                    }

                # 前向传播
                outputs = self.model(inputs)

                # 计算损失
                if isinstance(self.criterion, CombinedLoss):
                    loss_dict = self.criterion(outputs, targets)
                    loss = loss_dict['total_loss']
                else:
                    loss = self.criterion(outputs['global_subcat_logits'], targets['subcategory'])

                total_loss += loss.item()
                num_batches += 1

                # 收集预测和目标
                if 'global_subcat_probs' in outputs:
                    probs = outputs['global_subcat_probs']
                    logits = outputs['global_subcat_logits']
                else:
                    probs = outputs['probs']
                    logits = outputs['logits']

                all_preds.append(probs.cpu())
                all_targets.append(targets['subcategory'].cpu())
                all_logits.append(logits.cpu())

                pbar.set_postfix({'loss': loss.item()})

        # 计算指标
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)

        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_logits = torch.cat(all_logits, dim=0)

        metrics = self._compute_metrics(all_preds, all_targets)
        metrics['val_loss'] = avg_loss

        # 校准
        if self.use_calibration:
            # 对于多标签，使用第一个正标签作为类别
            category_labels = torch.argmax(all_targets, dim=-1)
            category_logits = all_logits

            # 计算校准前的ECE
            ece_before = CalibrationMetrics.expected_calibration_error(
                torch.softmax(category_logits, dim=-1),
                category_labels
            )
            metrics['ece_before_calibration'] = ece_before

        self.val_metrics.append(metrics)

        return metrics

    def _compute_metrics(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        计算评估指标

        Args:
            preds: 预测概率 [N, num_classes]
            targets: 目标标签 [N, num_classes]

        Returns:
            指标字典
        """
        # 多标签指标
        pred_binary = (preds > 0.5).float()

        # Hamming Loss
        hamming_loss = (pred_binary != targets).float().mean().item()

        # Precision, Recall, F1
        tp = (pred_binary * targets).sum(dim=0)
        fp = (pred_binary * (1 - targets)).sum(dim=0)
        fn = ((1 - pred_binary) * targets).sum(dim=0)

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # 宏平均和微平均
        macro_precision = precision.mean().item()
        macro_recall = recall.mean().item()
        macro_f1 = f1.mean().item()

        tp_total = tp.sum()
        fp_total = fp.sum()
        fn_total = fn.sum()

        micro_precision = (tp_total / (tp_total + fp_total + 1e-8)).item()
        micro_recall = (tp_total / (tp_total + fn_total + 1e-8)).item()
        micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-8))

        return {
            'hamming_loss': hamming_loss,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'micro_precision': micro_precision,
            'micro_recall': micro_recall,
            'micro_f1': micro_f1
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        early_stopping_patience: int = 10,
        save_dir: str = './checkpoints'
    ):
        """
        训练模型

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 训练轮数
            early_stopping_patience: 早停耐心值
            save_dir: 模型保存目录
        """
        os.makedirs(save_dir, exist_ok=True)

        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            # 训练
            train_metrics = self.train_epoch(train_loader, epoch)

            # 验证
            val_metrics = self.validate(val_loader, epoch)

            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step(val_metrics['val_loss'])

            # 打印指标
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train Loss: {train_metrics['train_loss']:.4f}")
            print(f"Val Loss: {val_metrics['val_loss']:.4f}")
            print(f"Macro F1: {val_metrics['macro_f1']:.4f}")
            print(f"Micro F1: {val_metrics['micro_f1']:.4f}")

            # 早停和模型保存
            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                self.best_model_state = self.model.state_dict().copy()
                patience_counter = 0

                # 保存最佳模型
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_metrics['val_loss'],
                    'val_metrics': val_metrics
                }, os.path.join(save_dir, 'best_model.pth'))

                print("✓ Best model saved")
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        # 保存训练历史
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics
        }
        with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    def calibrate(self, val_loader: DataLoader):
        """
        在验证集上校准模型

        Args:
            val_loader: 验证数据加载器
        """
        if not self.use_calibration:
            return

        print("Calibrating model...")

        self.model.eval()
        all_logits = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                # 处理不同的数据格式
                if isinstance(batch, dict):
                    # 字典格式
                    inputs = batch['features'].to(self.device)
                    targets = batch['category'].to(self.device)
                else:
                    # 元组格式: (video, label, info)
                    video, label, info = batch
                    inputs = video.to(self.device)
                    if isinstance(label, (list, tuple)):
                        label = torch.tensor(label)
                    targets = label.to(self.device)

                outputs = self.model(inputs)
                logits = outputs['category_logits']

                all_logits.append(logits.cpu())
                all_labels.append(targets.cpu())

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        # 学习温度参数
        self.temperature_scaling.fit(all_logits, all_labels)

        print(f"Optimal temperature: {self.temperature_scaling.get_temperature():.4f}")

        # 计算校准后的ECE
        calibrated_probs = self.temperature_scaling(all_logits)
        ece_after = CalibrationMetrics.expected_calibration_error(calibrated_probs, all_labels)
        print(f"ECE after calibration: {ece_after:.4f}")
