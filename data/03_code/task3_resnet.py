import pandas as pd
import numpy as np
import os
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, Input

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
    'Light rain': './data_Cu/light_Cu.xlsx',
    'Moderate rain': './data_Cu/moderate_Cu.xlsx',
    'Heavy rain': './data_Cu/heavy_Cu.xlsx'
}
LABEL_MAP = {'Light rain': 0, 'Moderate rain': 1, 'Heavy rain': 2}
INV_LABEL_MAP = {0: 'Light rain', 1: 'Moderate rain', 2: 'Heavy rain'}
TARGET_NAMES = ['Light rain', 'Moderate rain', 'Heavy rain']

FS = 100 
WINDOW_SEC = 10.0 
STEP_SEC = 5.0  

# ==========================================
# 数据加载与频域图提取
# ==========================================
def load_and_slice_data(file_paths):
    print("正在加载并切分数据 (ResNet)...")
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

def extract_mel_spectrograms(segments, sr=FS):
    print("正在提取二维梅尔频谱图像特征...")
    spectrograms = []
    for seg in segments:
        # 针对 100Hz 采样率的参数设置
        S = librosa.feature.melspectrogram(y=seg, sr=sr, n_fft=64, hop_length=16, n_mels=16)
        S_dB = librosa.power_to_db(S, ref=np.max)
        spectrograms.append(S_dB)
    X_spec = np.array(spectrograms)
    # CNN 需要通道维度，将 (样本数, H, W) 变为 (样本数, H, W, 1)
    return X_spec[..., np.newaxis] 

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
# 构建与训练 ResNet
# ==========================================
X_raw, y = load_and_slice_data(FILE_PATHS)

if len(X_raw) == 0:
    raise ValueError("🚨 严重错误：没有加载到任何数据！请检查路径。")

# 提取特征
X_cnn = extract_mel_spectrograms(X_raw)

# 使用自定义的严谨时序划分法
X_train, X_test, y_train, y_test = chronological_split(X_cnn, y, test_size=0.2)
print(f"数据处理完毕！训练集: {len(X_train)} 个样本，测试集: {len(X_test)} 个样本")

def build_mini_resnet(input_shape, num_classes):
    inputs = Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(inputs)
    
    # 残差块定义
    def residual_block(tensor, filters):
        y = layers.Conv2D(filters, (3, 3), padding='same', activation='relu')(tensor)
        y = layers.Conv2D(filters, (3, 3), padding='same')(y)
        if tensor.shape[-1] != filters:
            tensor = layers.Conv2D(filters, (1, 1), padding='same')(tensor)
        out = layers.Add()([tensor, y]) # 残差连接
        return layers.Activation('relu')(out)

    x = residual_block(x, 32)
    x = layers.MaxPooling2D((2, 2))(x)
    x = residual_block(x, 64)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x) # 增加 Dropout 防止过拟合
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs=inputs, outputs=outputs)

print("\n开始训练 ResNet 模型...")
resnet_model = build_mini_resnet(X_train.shape[1:], num_classes=3)
resnet_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 训练模型
history = resnet_model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# 获取预测结果 (概率最大的类别索引)
preds_probs = resnet_model.predict(X_test, verbose=0)
y_pred = np.argmax(preds_probs, axis=1)

# ==========================================
# 全方位模型评估可视化
# ==========================================
print("\n" + "="*40)
print("模型综合评估报告 (ResNet)")
print("="*40)

acc = accuracy_score(y_test, y_pred)
print(f"ResNet 整体测试集准确率 (Accuracy): {acc*100:.2f}%\n")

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

# 图2：随机抽取 100 个样本的真实与预测对比
samples_to_show = len(y_test) 
# np.random.seed(42) 
# random_indices = np.random.choice(len(y_test), samples_to_show, replace=False)
# random_indices.sort() 

x_axis = np.arange(samples_to_show)

axes[1].scatter(x_axis, y_test, color='blue', label='Actual', alpha=0.5, s=30)
axes[1].scatter(x_axis, y_pred, color='red', marker='x', label='Predicted', s=30)
axes[1].set_yticks([0, 1, 2])
axes[1].set_yticklabels(TARGET_NAMES)
axes[1].set_title(f'Actual vs. Predicted')
axes[1].set_xlabel('Sample Index')
axes[1].legend()

plt.tight_layout()
plt.savefig('resnet_evaluation_results.jpg', dpi=150)
plt.show()

print("评估结果图像已保存为 'resnet_evaluation_results.jpg'")