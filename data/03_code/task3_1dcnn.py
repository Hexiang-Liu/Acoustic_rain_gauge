import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, Input

# ==========================================
# 🚨 新增：固定随机种子，确保每次运行准确率完全一致！
# ==========================================
import random
seed_value = 42
os.environ['PYTHONHASHSEED'] = str(seed_value)
random.seed(seed_value)
np.random.seed(seed_value)
tf.random.set_seed(seed_value)

# ==========================================
# 全局配置 (解决中文显示问题)
# ==========================================
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei'] 
# plt.rcParams['axes.unicode_minus'] = False

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
# 用来正常显示坐标轴上的负号（避免负号变成方块）
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

FILE_PATHS = {
    'Light rain': './data_plastic/light_plastic.xlsx',
    'Moderate rain': './data_plastic/moderate_plastic.xlsx',
    'Heavy rain': './data_plastic/heavy_plastic.xlsx'
}
LABEL_MAP = {'Light rain': 0, 'Moderate rain': 1, 'Heavy rain': 2}
INV_LABEL_MAP = {0: 'Light rain', 1: 'Moderate rain', 2: 'Heavy rain'}
TARGET_NAMES = ['Light rain', 'Moderate rain', 'Heavy rain']

FS = 100 
WINDOW_SEC = 10.0 
STEP_SEC = 5.0   

# ==========================================
# 数据加载模块
# ==========================================
def load_and_slice_data(file_paths):
    print("正在加载并切分数据...")
    window_pts = int(WINDOW_SEC * FS)
    step_pts = int(STEP_SEC * FS)
    X_raw, y = [], []
    
    for label_name, file_path in file_paths.items():
        if not os.path.exists(file_path):
            print(f"❌ 警告: 找不到文件 {file_path}，已跳过！请检查路径。")
            continue
            
        print(f"✅ 成功读取: {file_path}")
        df = pd.read_excel(file_path)
        voltage = df.iloc[:, 1].values if len(df.columns) >= 2 else df.iloc[:, 0].values
        voltage = voltage - np.mean(voltage) # 去均值化
        
        for start in range(0, len(voltage) - window_pts + 1, step_pts):
            X_raw.append(voltage[start : start + window_pts])
            y.append(LABEL_MAP[label_name])
            
    return np.array(X_raw), np.array(y)

# ==========================================
# 🚨 修改：替换掉 librosa 梅尔频谱，直接格式化为 1D 信号
# ==========================================
def format_1d_input(segments):
    print("正在格式化 1D 原始波形数据...")
    # Deep learning models (e.g. Conv1D) need an explicit channel dimension.
    # Shape changes from (n_samples, 1000) to (n_samples, 1000, 1) for a 10-s window at 100 Hz.
    return segments[..., np.newaxis] 

# ==========================================
# 严谨的时间序列划分函数 (彻底杜绝数据泄露)
# ==========================================
def chronological_split(X, y, test_size=0.2):
    X_train, X_test, y_train, y_test = [], [], [], []
    classes = np.unique(y)
    
    for cls in classes:
        idx = np.where(y == cls)[0]
        split_point = int(len(idx) * (1 - test_size))
        
        train_idx = idx[:split_point]
        test_idx = idx[split_point:]
        
        X_train.extend(X[train_idx])
        y_train.extend(y[train_idx])
        X_test.extend(X[test_idx])
        y_test.extend(y[test_idx])
        
    return np.array(X_train), np.array(X_test), np.array(y_train), np.array(y_test)

# ==========================================
# 🚨 修改：构建与训练 1D-ResNet
# ==========================================
X_raw, y = load_and_slice_data(FILE_PATHS)

if len(X_raw) == 0:
    raise ValueError("🚨 严重错误：没有加载到任何数据！请检查路径。")

# 提取 1D 特征
X_cnn = format_1d_input(X_raw)

# 使用自定义的严谨时序划分法
X_train, X_test, y_train, y_test = chronological_split(X_cnn, y, test_size=0.2)
print(f"数据处理完毕！训练集: {len(X_train)} 个样本，测试集: {len(X_test)} 个样本")

def build_1d_resnet(input_shape, num_classes):
    inputs = Input(shape=input_shape)
    # 将所有的 Conv2D 替换为 Conv1D (核大小从 (3,3) 变为 3)
    x = layers.Conv1D(32, 3, padding='same', activation='relu')(inputs)
    
    # 1D 残差块定义
    def residual_block_1d(tensor, filters):
        y = layers.Conv1D(filters, 3, padding='same', activation='relu')(tensor)
        y = layers.Conv1D(filters, 3, padding='same')(y)
        if tensor.shape[-1] != filters:
            tensor = layers.Conv1D(filters, 1, padding='same')(tensor)
        out = layers.Add()([tensor, y]) # 残差连接
        return layers.Activation('relu')(out)

    x = residual_block_1d(x, 32)
    # MaxPooling2D 变为 MaxPooling1D
    x = layers.MaxPooling1D(2)(x) 
    x = residual_block_1d(x, 64)
    x = layers.MaxPooling1D(2)(x)
    
    # GlobalAveragePooling2D 变为 GlobalAveragePooling1D
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x) # 增加 Dropout 防止过拟合
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs=inputs, outputs=outputs)

print("\n开始训练 1D-ResNet 模型...")
# 调用新的 1D 网络构建函数
resnet_model = build_1d_resnet(X_train.shape[1:], num_classes=3)
resnet_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 训练模型 (因为 1D 模型极其轻量化，运算非常快，这里 epochs=20 是非常合适的)
history = resnet_model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# 获取预测结果 (概率最大的类别索引)
preds_probs = resnet_model.predict(X_test, verbose=0)
y_pred = np.argmax(preds_probs, axis=1)

# ==========================================
# 全方位模型评估可视化
# ==========================================
print("\n" + "="*40)
print("模型综合评估报告 (1D-ResNet)")
print("="*40)

acc = accuracy_score(y_test, y_pred)
print(f"1D-ResNet 整体测试集准确率 (Accuracy): {acc*100:.2f}%\n")

print("详细分类指标报告 (Classification Report):")
print(classification_report(y_test, y_pred, target_names=TARGET_NAMES))

fig, axes = plt.subplots(1, 2, figsize=(10, 3))

# 图1：混淆矩阵
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES)
axes[0].set_title('Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# 图2：随机抽取样本的真实与预测对比
samples_to_show = len(y_test) 

x_axis = np.arange(samples_to_show)

axes[1].scatter(x_axis, y_test, color='blue', label='Actual', alpha=0.5, s=30)
axes[1].scatter(x_axis, y_pred, color='red', marker='x', label='Predicted', s=30)
axes[1].set_yticks([0, 1, 2])
axes[1].set_yticklabels(TARGET_NAMES)
axes[1].set_title(f'Actual vs. Predicted')
axes[1].set_xlabel('Sample Index')
axes[1].legend()

plt.tight_layout()
plt.savefig('1d_resnet_evaluation_results.jpg', dpi=150)
plt.show()

print("评估结果图像已保存为 '1d_resnet_evaluation_results.jpg'")