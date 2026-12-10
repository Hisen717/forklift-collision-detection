"""
数据增强模块 - 针对IMU时间序列数据
实现时间扭曲、幅度缩放、高斯噪声、窗口抖动
"""
import numpy as np
from scipy.interpolate import CubicSpline
import os
import json
from datetime import datetime

class IMUDataAugmenter:
    def __init__(self, random_seed=42):
        self.random_seed = random_seed
        np.random.seed(random_seed)

    def time_warping(self, X, sigma=0.2, knot=4):
        """
        时间扭曲 - 通过样条插值实现时间轴的非线性变换
        Args:
            X: (n_samples, n_timesteps, n_features)
            sigma: 扭曲强度
            knot: 控制点数量
        """
        n_samples, n_timesteps, n_features = X.shape
        X_aug = np.zeros_like(X)

        for i in range(n_samples):
            # 生成随机扭曲曲线
            orig_steps = np.arange(n_timesteps)
            random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot+2,))
            warp_steps = np.linspace(0, n_timesteps-1, num=knot+2)

            # 使用样条插值
            time_warp = CubicSpline(warp_steps, warp_steps * random_warps)
            warped_time = time_warp(orig_steps)

            # 限制在有效范围内
            warped_time = np.clip(warped_time, 0, n_timesteps-1)

            # 对每个特征进行插值
            for j in range(n_features):
                interpolator = CubicSpline(orig_steps, X[i, :, j])
                X_aug[i, :, j] = interpolator(warped_time)

        return X_aug

    def magnitude_scaling(self, X, sigma=0.1):
        """
        幅度缩放 - 对每个样本乘以随机缩放因子
        Args:
            X: (n_samples, n_timesteps, n_features)
            sigma: 缩放因子的标准差
        """
        n_samples = X.shape[0]
        scaling_factors = np.random.normal(loc=1.0, scale=sigma, size=(n_samples, 1, 1))
        # 限制在0.9-1.1范围内
        scaling_factors = np.clip(scaling_factors, 0.9, 1.1)
        return X * scaling_factors

    def add_gaussian_noise(self, X, snr_db=25):
        """
        添加高斯噪声 - 基于信噪比
        Args:
            X: (n_samples, n_timesteps, n_features)
            snr_db: 信噪比（分贝）
        """
        n_samples, n_timesteps, n_features = X.shape
        X_aug = np.zeros_like(X)

        for i in range(n_samples):
            for j in range(n_features):
                signal = X[i, :, j]
                signal_power = np.mean(signal ** 2)

                # 计算噪声功率
                snr_linear = 10 ** (snr_db / 10)
                noise_power = signal_power / snr_linear

                # 生成噪声
                noise = np.random.normal(0, np.sqrt(noise_power), n_timesteps)
                X_aug[i, :, j] = signal + noise

        return X_aug

    def window_jittering(self, X, max_jitter=3):
        """
        窗口抖动 - 随机时间偏移
        Args:
            X: (n_samples, n_timesteps, n_features)
            max_jitter: 最大偏移量
        """
        n_samples, n_timesteps, n_features = X.shape
        X_aug = np.zeros_like(X)

        for i in range(n_samples):
            jitter = np.random.randint(-max_jitter, max_jitter+1)

            if jitter > 0:
                X_aug[i, jitter:, :] = X[i, :-jitter, :]
                X_aug[i, :jitter, :] = X[i, 0, :]  # 用第一个值填充
            elif jitter < 0:
                X_aug[i, :jitter, :] = X[i, -jitter:, :]
                X_aug[i, jitter:, :] = X[i, -1, :]  # 用最后一个值填充
            else:
                X_aug[i] = X[i]

        return X_aug

    def augment_dataset(self, X, y, target_size=300, methods=['all']):
        """
        数据集增强 - 组合多种方法
        Args:
            X: 原始数据 (n_samples, n_timesteps, n_features)
            y: 标签 (n_samples,)
            target_size: 目标样本数
            methods: 增强方法列表
        """
        n_original = X.shape[0]
        n_to_generate = target_size - n_original

        if n_to_generate <= 0:
            return X, y

        print(f"原始样本数: {n_original}")
        print(f"目标样本数: {target_size}")
        print(f"需要生成: {n_to_generate} 个样本")

        # 初始化增强数据列表
        X_augmented = [X]
        y_augmented = [y]

        # 定义增强方法
        aug_methods = {
            'time_warp': lambda x: self.time_warping(x, sigma=0.2),
            'magnitude': lambda x: self.magnitude_scaling(x, sigma=0.1),
            'noise_20': lambda x: self.add_gaussian_noise(x, snr_db=20),
            'noise_25': lambda x: self.add_gaussian_noise(x, snr_db=25),
            'noise_30': lambda x: self.add_gaussian_noise(x, snr_db=30),
            'jitter': lambda x: self.window_jittering(x, max_jitter=3),
        }

        # 组合方法
        combined_methods = [
            ['time_warp'],
            ['magnitude'],
            ['noise_25'],
            ['jitter'],
            ['time_warp', 'noise_30'],
            ['magnitude', 'noise_25'],
            ['jitter', 'magnitude'],
        ]

        generated = 0
        method_idx = 0

        while generated < n_to_generate:
            # 循环使用不同的增强方法
            methods_to_apply = combined_methods[method_idx % len(combined_methods)]

            # 应用增强
            X_temp = X.copy()
            for method_name in methods_to_apply:
                X_temp = aug_methods[method_name](X_temp)

            X_augmented.append(X_temp)
            y_augmented.append(y)

            generated += n_original
            method_idx += 1

            print(f"已生成: {min(generated, n_to_generate)}/{n_to_generate} (方法: {'+'.join(methods_to_apply)})")

        # 合并所有数据
        X_final = np.concatenate(X_augmented, axis=0)
        y_final = np.concatenate(y_augmented, axis=0)

        # 截取到目标大小
        if X_final.shape[0] > target_size:
            indices = np.random.choice(X_final.shape[0], target_size, replace=False)
            X_final = X_final[indices]
            y_final = y_final[indices]

        print(f"\n最终数据集大小: {X_final.shape[0]}")
        print(f"类别分布: {np.bincount(y_final)}")

        return X_final, y_final


def main():
    """主函数 - 执行数据增强"""
    print("="*60)
    print("IMU数据增强 - 开始")
    print("="*60)

    # 加载原始数据
    data_dir = './sensor_analysis/processed_data'
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))

    print(f"\n原始训练集: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"类别分布: {np.bincount(y_train)}")

    # 创建增强器
    augmenter = IMUDataAugmenter(random_seed=42)

    # 执行增强
    X_train_aug, y_train_aug = augmenter.augment_dataset(
        X_train, y_train,
        target_size=280,  # 目标280个样本
        methods=['all']
    )

    # 创建输出目录
    output_dir = './sensor_analysis/processed_data/augmented'
    os.makedirs(output_dir, exist_ok=True)

    # 保存增强后的数据
    np.save(os.path.join(output_dir, 'X_train_augmented.npy'), X_train_aug)
    np.save(os.path.join(output_dir, 'y_train_augmented.npy'), y_train_aug)

    # 保存元数据
    metadata = {
        'original_size': int(X_train.shape[0]),
        'augmented_size': int(X_train_aug.shape[0]),
        'augmentation_factor': float(X_train_aug.shape[0] / X_train.shape[0]),
        'original_distribution': np.bincount(y_train).tolist(),
        'augmented_distribution': np.bincount(y_train_aug).tolist(),
        'timestamp': datetime.now().isoformat(),
        'methods_used': ['time_warping', 'magnitude_scaling', 'gaussian_noise', 'window_jittering'],
    }

    with open(os.path.join(output_dir, 'augmentation_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n增强数据已保存到: {output_dir}")
    print(f"  - X_train_augmented.npy: {X_train_aug.shape}")
    print(f"  - y_train_augmented.npy: {y_train_aug.shape}")
    print(f"  - augmentation_metadata.json")

    print("\n" + "="*60)
    print("数据增强完成！")
    print("="*60)


if __name__ == '__main__':
    main()
