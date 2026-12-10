"""
Training pipeline for Forklift Collision Detection.

Trains and compares CNN, LSTM, GRU models on IMU sensor data.
Usage: python train.py [--data_dir PATH] [--model cnn|lstm|gru|all]
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from data_parser import SensorDataParser
from model import SensorCNN1D, SensorLSTM, SensorGRU, CollisionDetectionTrainer


def load_or_build_data(data_dir, processed_dir, window_size=50, step_size=25):
    """Load cached .npy files or build dataset from raw data."""
    meta_path = os.path.join(processed_dir, 'metadata.json')

    if os.path.exists(meta_path):
        print(f"Loading cached data from {processed_dir}")
        X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
        X_val = np.load(os.path.join(processed_dir, 'X_val.npy'))
        X_test = np.load(os.path.join(processed_dir, 'X_test.npy'))
        y_train = np.load(os.path.join(processed_dir, 'y_train.npy'))
        y_val = np.load(os.path.join(processed_dir, 'y_val.npy'))
        y_test = np.load(os.path.join(processed_dir, 'y_test.npy'))

        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        return X_train, X_val, X_test, y_train, y_val, y_test, metadata

    print("No cached data found, building dataset from raw files...")
    parser = SensorDataParser()
    X_train, X_val, X_test, y_train, y_val, y_test = parser.build_dataset(
        data_dir, window_size=window_size, step_size=step_size,
        output_dir=processed_dir
    )

    with open(meta_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    return X_train, X_val, X_test, y_train, y_val, y_test, metadata


def make_loaders(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=32):
    """Create PyTorch DataLoaders."""
    train_ds = TensorDataset(
        torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_ds = TensorDataset(
        torch.FloatTensor(X_val), torch.LongTensor(y_val))
    test_ds = TensorDataset(
        torch.FloatTensor(X_test), torch.LongTensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def train_single_model(model_name, model, train_loader, val_loader, test_loader,
                       class_weights, device, output_dir, epochs=100):
    """Train one model and generate evaluation report."""
    save_dir = os.path.join(output_dir, model_name, 'checkpoints')
    report_dir = os.path.join(output_dir, model_name, 'report')

    trainer = CollisionDetectionTrainer(
        model=model,
        device=device,
        learning_rate=1e-3,
        focal_loss_alpha=0.75,
        focal_loss_gamma=2.0,
        class_weights=class_weights,
        save_dir=save_dir,
    )

    print(f"\n{'#'*80}")
    print(f"# Training: {model_name}")
    print(f"# Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'#'*80}")

    history = trainer.train(train_loader, val_loader, epochs=epochs, early_stopping_patience=15)

    # Plot training curves
    curves_path = os.path.join(report_dir, 'training_curves.png')
    os.makedirs(report_dir, exist_ok=True)
    trainer.plot_training_curves(history, curves_path)

    # Load best model and evaluate on test set
    best_path = os.path.join(save_dir, 'best_model.pth')
    if os.path.exists(best_path):
        trainer.load_model(best_path)

    test_metrics = trainer.generate_report(test_loader, report_dir, val_loader=val_loader)

    # Save history
    history_path = os.path.join(report_dir, 'history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    return test_metrics


def main():
    parser = argparse.ArgumentParser(description='Train collision detection models')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Path to raw sensor data directory')
    parser.add_argument('--model', type=str, default='all',
                        choices=['cnn', 'lstm', 'gru', 'all'],
                        help='Which model to train')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--window_size', type=int, default=50)
    parser.add_argument('--step_size', type=int, default=25)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    # Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    if args.data_dir is None:
        args.data_dir = os.path.join(project_root, '数据采集_extracted', '数据采集')

    processed_dir = os.path.join(script_dir, 'processed_data')
    output_dir = os.path.join(script_dir, 'results')
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isdir(args.data_dir):
        print(f"Data directory not found: {args.data_dir}")
        sys.exit(1)

    # Device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    print(f"Device: {device}")

    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test, metadata = load_or_build_data(
        args.data_dir, processed_dir, args.window_size, args.step_size
    )

    print(f"\nDataset: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    print(f"Positive rate: train={y_train.mean():.3f}, val={y_val.mean():.3f}, test={y_test.mean():.3f}")

    class_weights = metadata.get('class_weights', None)
    if class_weights:
        print(f"Class weights: {class_weights}")

    # DataLoaders
    train_loader, val_loader, test_loader = make_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, args.batch_size
    )

    # Define models to train
    models = {}
    if args.model in ('cnn', 'all'):
        models['CNN'] = SensorCNN1D(input_channels=6)
    if args.model in ('lstm', 'all'):
        models['LSTM'] = SensorLSTM(input_size=6)
    if args.model in ('gru', 'all'):
        models['GRU'] = SensorGRU(input_size=6)

    # Train and collect results
    all_results = {}
    for name, model in models.items():
        metrics = train_single_model(
            model_name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            class_weights=class_weights,
            device=device,
            output_dir=output_dir,
            epochs=args.epochs,
        )
        all_results[name] = {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1': float(metrics['f1']),
            'auc': float(metrics['auc']),
            'loss': float(metrics['loss']),
        }

    # Print comparison
    if len(all_results) > 1:
        print(f"\n{'='*80}")
        print("MODEL COMPARISON")
        print(f"{'='*80}")
        print(f"{'Model':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'AUC':<12}")
        print(f"{'-'*70}")
        for name, r in all_results.items():
            print(f"{name:<10} {r['accuracy']:<12.4f} {r['precision']:<12.4f} "
                  f"{r['recall']:<12.4f} {r['f1']:<12.4f} {r['auc']:<12.4f}")
        print(f"{'='*80}")

    # Save comparison
    comparison_path = os.path.join(output_dir, 'comparison.json')
    with open(comparison_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nComparison saved to {comparison_path}")


if __name__ == '__main__':
    main()
