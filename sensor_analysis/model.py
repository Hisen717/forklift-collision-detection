import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import json
from typing import Dict, Optional, Tuple


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""

    def __init__(self, alpha=0.25, gamma=2.0):
        """
        Args:
            alpha: weighting factor for positive class (default: 0.25)
            gamma: focusing parameter (default: 2.0)
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        """
        Args:
            inputs: predictions (B,) after sigmoid
            targets: ground truth labels (B,)
        """
        # Ensure inputs are probabilities
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')

        # Calculate focal weight
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        focal_weight = (1 - pt) ** self.gamma

        # Apply alpha weighting
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        # Combine weights
        loss = alpha_weight * focal_weight * BCE_loss

        return loss.mean()


class SensorCNN1D(nn.Module):
    """1D CNN Sensor Encoder for collision detection

    Architecture matching the paper's sensor encoder:
    - Input: (B, T, Ds) where T=50, Ds=6
    - Transpose to (B, Ds, T) for Conv1d
    - Conv Block 1: Conv1d(6, 32, kernel_size=5, padding=2) -> BN -> ReLU -> MaxPool1d(2)
    - Conv Block 2: Conv1d(32, 64, kernel_size=5, padding=2) -> BN -> ReLU -> MaxPool1d(2)
    - Conv Block 3: Conv1d(64, 128, kernel_size=3, padding=1) -> BN -> ReLU
    - Global Average Pooling
    - FC: 128 -> 64 -> ReLU -> Dropout(0.5) -> 1 -> Sigmoid
    """

    def __init__(self, input_channels=6, dropout_rate=0.5):
        super(SensorCNN1D, self).__init__()

        # Conv Block 1
        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)

        # Conv Block 2
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)

        # Conv Block 3
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        # Fully connected layers
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """
        Args:
            x: (B, T, Ds) = (batch_size, 50, 6)
        Returns:
            output: (B,) collision probability
        """
        # Transpose to (B, Ds, T) for Conv1d
        x = x.transpose(1, 2)  # (B, 6, 50)

        # Conv Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)  # (B, 32, 25)

        # Conv Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)  # (B, 64, 12)

        # Conv Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)  # (B, 128, 12)

        # Global Average Pooling
        x = F.adaptive_avg_pool1d(x, 1)  # (B, 128, 1)
        x = x.squeeze(-1)  # (B, 128)

        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)

        return x.squeeze(-1)  # (B,)


class SensorLSTM(nn.Module):
    """LSTM baseline model for comparison

    Architecture:
    - Input: (B, T, Ds)
    - LSTM(input_size=6, hidden_size=64, num_layers=2, batch_first=True, dropout=0.3, bidirectional=True)
    - Take last hidden state (both directions concatenated = 128)
    - FC: 128 -> 64 -> ReLU -> Dropout(0.5) -> 1 -> Sigmoid
    """

    def __init__(self, input_size=6, hidden_size=64, num_layers=2, dropout_rate=0.5):
        super(SensorLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0,
            bidirectional=True
        )

        # Bidirectional doubles the hidden size
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """
        Args:
            x: (B, T, Ds) = (batch_size, 50, 6)
        Returns:
            output: (B,) collision probability
        """
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (B, T, 128)

        # Take the last hidden state from both directions
        # h_n shape: (num_layers * 2, B, hidden_size)
        # We want the last layer's both directions
        h_forward = h_n[-2, :, :]  # (B, hidden_size)
        h_backward = h_n[-1, :, :]  # (B, hidden_size)
        h_concat = torch.cat([h_forward, h_backward], dim=1)  # (B, 128)

        # Fully connected layers
        x = self.fc1(h_concat)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)

        return x.squeeze(-1)  # (B,)


class SensorGRU(nn.Module):
    """GRU baseline model - lighter weight alternative"""

    def __init__(self, input_size=6, hidden_size=64, num_layers=2, dropout_rate=0.5):
        super(SensorGRU, self).__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0,
            bidirectional=True
        )

        # Bidirectional doubles the hidden size
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """
        Args:
            x: (B, T, Ds) = (batch_size, 50, 6)
        Returns:
            output: (B,) collision probability
        """
        # GRU forward
        gru_out, h_n = self.gru(x)  # gru_out: (B, T, 128)

        # Take the last hidden state from both directions
        # h_n shape: (num_layers * 2, B, hidden_size)
        h_forward = h_n[-2, :, :]  # (B, hidden_size)
        h_backward = h_n[-1, :, :]  # (B, hidden_size)
        h_concat = torch.cat([h_forward, h_backward], dim=1)  # (B, 128)

        # Fully connected layers
        x = self.fc1(h_concat)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)

        return x.squeeze(-1)  # (B,)


class CollisionDetectionTrainer:
    """Training and evaluation manager"""

    def __init__(self, model, device='cuda', learning_rate=1e-3,
                 focal_loss_alpha=0.75, focal_loss_gamma=2.0,
                 class_weights=None, save_dir='sensor_analysis/checkpoints'):
        """
        Args:
            model: PyTorch model
            device: 'cuda' or 'cpu'
            learning_rate: initial learning rate
            focal_loss_alpha: focal loss alpha parameter
            focal_loss_gamma: focal loss gamma parameter
            class_weights: optional class weights for weighted BCE
            save_dir: directory to save checkpoints
        """
        # Auto-detect device
        if device == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            device = 'cpu'

        self.device = device
        self.model = model.to(device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        self.criterion = FocalLoss(alpha=focal_loss_alpha, gamma=focal_loss_gamma)
        self.save_dir = save_dir

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Store class weights if provided
        self.class_weights = None
        if class_weights is not None:
            if isinstance(class_weights, dict):
                # Convert dict keys to int, build tensor indexed by class
                max_cls = max(int(k) for k in class_weights)
                weights = [class_weights.get(str(i), class_weights.get(i, 1.0)) for i in range(max_cls + 1)]
                self.class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
            else:
                self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    def train_epoch(self, dataloader) -> Dict:
        """Train one epoch, return metrics dict"""
        self.model.train()

        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch_idx, (data, labels) in enumerate(dataloader):
            data = data.to(self.device)
            labels = labels.to(self.device).float()

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)
            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Record metrics
            total_loss += loss.item()
            all_preds.extend((outputs > 0.5).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_preds)

        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }

    def _find_optimal_threshold(self, labels, probs):
        """Find threshold that maximizes F1 score."""
        best_f1 = 0.0
        best_thresh = 0.5
        for thresh in np.arange(0.1, 0.9, 0.05):
            preds = [1 if p > thresh else 0 for p in probs]
            f1_val = f1_score(labels, preds, zero_division=0)
            if f1_val > best_f1:
                best_f1 = f1_val
                best_thresh = thresh
        return best_thresh

    def evaluate(self, dataloader, threshold=None) -> Dict:
        """Evaluate on a dataset, return metrics dict.

        If threshold is None, finds optimal threshold from predictions.
        """
        self.model.eval()

        total_loss = 0.0
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for data, labels in dataloader:
                data = data.to(self.device)
                labels = labels.to(self.device).float()

                # Forward pass
                outputs = self.model(data)
                loss = self.criterion(outputs, labels)

                # Record metrics
                total_loss += loss.item()
                all_probs.extend(outputs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Find optimal threshold if not provided
        if threshold is None and len(np.unique(all_labels)) > 1:
            threshold = self._find_optimal_threshold(all_labels, all_probs)
        elif threshold is None:
            threshold = 0.5

        all_preds = [1 if p > threshold else 0 for p in all_probs]

        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_preds)

        # Handle edge cases for precision, recall, f1
        try:
            precision = precision_score(all_labels, all_preds, zero_division=0)
            recall = recall_score(all_labels, all_preds, zero_division=0)
            f1 = f1_score(all_labels, all_preds, zero_division=0)
        except:
            precision = recall = f1 = 0.0

        # Calculate AUC if both classes present
        try:
            if len(np.unique(all_labels)) > 1:
                auc = roc_auc_score(all_labels, all_probs)
            else:
                auc = 0.0
        except:
            auc = 0.0

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'threshold': threshold,
            'predictions': all_preds,
            'probabilities': all_probs,
            'labels': all_labels
        }

    def train(self, train_loader, val_loader, epochs=100, early_stopping_patience=15) -> Dict:
        """Full training loop with early stopping and checkpointing"""
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'val_auc': []
        }

        best_val_loss = float('inf')
        patience_counter = 0

        print("\n" + "="*80)
        print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Val F1':<12}")
        print("="*80)

        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(train_loader)

            # Validate
            val_metrics = self.evaluate(val_loader)

            # Record history
            history['train_loss'].append(train_metrics['loss'])
            history['train_acc'].append(train_metrics['accuracy'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc'].append(val_metrics['accuracy'])
            history['val_precision'].append(val_metrics['precision'])
            history['val_recall'].append(val_metrics['recall'])
            history['val_f1'].append(val_metrics['f1'])
            history['val_auc'].append(val_metrics['auc'])

            # Print progress
            print(f"{epoch+1:<8} {train_metrics['loss']:<12.4f} {train_metrics['accuracy']:<12.4f} "
                  f"{val_metrics['loss']:<12.4f} {val_metrics['accuracy']:<12.4f} {val_metrics['f1']:<12.4f}")

            # Learning rate scheduling
            self.scheduler.step(val_metrics['loss'])

            # Early stopping and checkpointing
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                # Save best model
                self.save_model(os.path.join(self.save_dir, 'best_model.pth'))
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

        print("="*80)
        print(f"Training completed. Best validation loss: {best_val_loss:.4f}")
        print("="*80 + "\n")

        return history

    def plot_training_curves(self, history, save_path):
        """Plot loss and metric curves for train/val"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        epochs = range(1, len(history['train_loss']) + 1)

        # Loss curve
        axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
        axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Accuracy curve
        axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Train Acc')
        axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Val Acc')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # F1 curve
        axes[1, 0].plot(epochs, history['val_f1'], 'g-', label='Val F1')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('Validation F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # AUC curve
        axes[1, 1].plot(epochs, history['val_auc'], 'm-', label='Val AUC')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('AUC')
        axes[1, 1].set_title('Validation AUC')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Training curves saved to: {save_path}")

    def plot_confusion_matrix(self, y_true, y_pred, save_path):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)

        # Set labels
        classes = ['Normal', 'Collision']
        ax.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               xticklabels=classes, yticklabels=classes,
               ylabel='True label',
               xlabel='Predicted label',
               title='Confusion Matrix')

        # Rotate the tick labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Confusion matrix saved to: {save_path}")

    def generate_report(self, test_loader, save_dir, val_loader=None) -> Dict:
        """Generate comprehensive evaluation report.

        If val_loader is provided, finds optimal threshold on validation set
        and applies it to test set.
        """
        print("\nGenerating evaluation report...")

        # Find optimal threshold from validation set if available
        threshold = None
        if val_loader is not None:
            val_metrics = self.evaluate(val_loader)
            threshold = val_metrics.get('threshold', 0.5)
            print(f"Optimal threshold from validation: {threshold:.2f}")

        # Evaluate on test set with the threshold
        test_metrics = self.evaluate(test_loader, threshold=threshold)
        print(f"Using threshold: {test_metrics['threshold']:.2f}")

        # Create report directory
        os.makedirs(save_dir, exist_ok=True)

        # Plot confusion matrix
        cm_path = os.path.join(save_dir, 'confusion_matrix.png')
        self.plot_confusion_matrix(test_metrics['labels'], test_metrics['predictions'], cm_path)

        # Generate classification report
        report_text = classification_report(
            test_metrics['labels'],
            test_metrics['predictions'],
            target_names=['Normal', 'Collision'],
            digits=4
        )

        # Save text report
        report_path = os.path.join(save_dir, 'classification_report.txt')
        with open(report_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("COLLISION DETECTION MODEL EVALUATION REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(f"Test Loss: {test_metrics['loss']:.4f}\n")
            f.write(f"Test Accuracy: {test_metrics['accuracy']:.4f}\n")
            f.write(f"Test Precision: {test_metrics['precision']:.4f}\n")
            f.write(f"Test Recall: {test_metrics['recall']:.4f}\n")
            f.write(f"Test F1 Score: {test_metrics['f1']:.4f}\n")
            f.write(f"Test AUC: {test_metrics['auc']:.4f}\n")
            f.write(f"Threshold: {test_metrics['threshold']:.2f}\n\n")
            f.write("="*60 + "\n")
            f.write("CLASSIFICATION REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(report_text)

        # Save JSON report
        json_report = {
            'test_loss': float(test_metrics['loss']),
            'test_accuracy': float(test_metrics['accuracy']),
            'test_precision': float(test_metrics['precision']),
            'test_recall': float(test_metrics['recall']),
            'test_f1': float(test_metrics['f1']),
            'test_auc': float(test_metrics['auc']),
            'threshold': float(test_metrics['threshold']),
        }

        json_path = os.path.join(save_dir, 'metrics.json')
        with open(json_path, 'w') as f:
            json.dump(json_report, f, indent=4)

        print(f"\nEvaluation report saved to: {save_dir}")
        print(f"  - Confusion matrix: {cm_path}")
        print(f"  - Classification report: {report_path}")
        print(f"  - Metrics JSON: {json_path}")

        return test_metrics

    def save_model(self, path):
        """Save model state dict and config"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_class': self.model.__class__.__name__
        }
        torch.save(checkpoint, path)

    def load_model(self, path):
        """Load model from checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from: {path}")
