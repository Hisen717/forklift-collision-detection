"""
分类器配置文件
"""

# 模型配置
MODEL_CONFIG = {
    'hierarchical': {
        'input_dim': 512,
        'hidden_dim': 256,
        'num_categories': 8,
        'num_subcategories': 24,
        'dropout': 0.3
    },
    'multi_label': {
        'input_dim': 512,
        'hidden_dims': [512, 256, 128],
        'num_classes': 24,
        'dropout': 0.3,
        'use_attention': True
    },
    'ensemble': {
        'ensemble_method': 'weighted_average',
        'weights': [0.4, 0.35, 0.25]
    }
}

# 训练配置
TRAINING_CONFIG = {
    'batch_size': 32,
    'num_epochs': 50,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'early_stopping_patience': 10,
    'gradient_clip_norm': 1.0,
    'scheduler': {
        'type': 'ReduceLROnPlateau',
        'mode': 'min',
        'factor': 0.5,
        'patience': 5
    }
}

# 损失函数配置
LOSS_CONFIG = {
    'use_focal': True,
    'use_hierarchical': True,
    'use_consistency': True,
    'focal_gamma': 2.0,
    'category_weight': 0.3,
    'subcategory_weight': 0.7,
    'consistency_weight': 0.1,
    'label_smoothing': 0.1
}

# 推理配置
INFERENCE_CONFIG = {
    'top_k': 3,
    'confidence_threshold': 0.5,
    'batch_size': 32,
    'use_calibration': True,
    'return_uncertainty': True
}

# 数据增强配置
AUGMENTATION_CONFIG = {
    'use_mixup': True,
    'mixup_alpha': 0.2,
    'use_cutmix': False,
    'use_noise': True,
    'noise_std': 0.01
}

# 评估配置
EVALUATION_CONFIG = {
    'metrics': [
        'accuracy',
        'precision',
        'recall',
        'f1',
        'hamming_loss',
        'ece',
        'mce'
    ],
    'confusion_matrix': {
        'normalize': 'true',
        'figsize': (20, 18),
        'cmap': 'Blues'
    }
}

# 路径配置
PATH_CONFIG = {
    'checkpoint_dir': './checkpoints',
    'log_dir': './logs',
    'result_dir': './results',
    'data_dir': './data'
}

# 设备配置
DEVICE_CONFIG = {
    'device': 'cuda',  # 'cuda' or 'cpu'
    'num_workers': 4,
    'pin_memory': True
}
