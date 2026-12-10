import numpy as np
import os

# 加载数据
data_dir = './sensor_analysis/processed_data'

X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
y_test = np.load(os.path.join(data_dir, 'y_test.npy'))

print("数据形状:")
print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")
print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
print(f"\n总窗口数: {X_train.shape[0] + X_val.shape[0] + X_test.shape[0]}")
print(f"\n类别分布:")
print(f"训练集: {np.bincount(y_train)}")
print(f"验证集: {np.bincount(y_val)}")
print(f"测试集: {np.bincount(y_test)}")
