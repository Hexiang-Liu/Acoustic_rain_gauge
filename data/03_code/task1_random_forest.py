import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei'] 
# plt.rcParams['axes.unicode_minus'] = False

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
# 用来正常显示坐标轴上的负号（避免负号变成方块）
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
# ==========================================
# 全局配置
# ==========================================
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
# 数据加载与特征提取
# ==========================================
def load_and_slice_data(file_paths):
    print("正在加载并切分数据 (随机森林)...")
    window_pts = int(WINDOW_SEC * FS)
    step_pts = int(STEP_SEC * FS)
    X_raw, y = [], []
    
    for label_name, file_path in file_paths.items():
        if not os.path.exists(file_path):
            continue
        df = pd.read_excel(file_path)
        voltage = df.iloc[:, 1].values if len(df.columns) >= 2 else df.iloc[:, 0].values
        voltage = voltage - np.mean(voltage)
        
        for start in range(0, len(voltage) - window_pts + 1, step_pts):
            X_raw.append(voltage[start : start + window_pts])
            y.append(LABEL_MAP[label_name])
            
    return np.array(X_raw), np.array(y)

def extract_time_domain_features(segments):
    features = []
    for seg in segments:
        rms = np.sqrt(np.mean(seg**2))
        zcr = len(np.where(np.diff(np.sign(seg)))[0]) / len(seg)
        ptp = np.max(seg) - np.min(seg)
        crest = np.max(np.abs(seg)) / (rms + 1e-8)

        # 2. 新增：频域特征 (频谱质心)
        # 做傅里叶变换
        fft_vals = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(len(seg), d=1/FS) # 这里 d=1/FS
        # 计算重心
        if np.sum(fft_vals) > 0:
            centroid = np.sum(freqs * fft_vals) / np.sum(fft_vals)
        else:
            centroid = 0

        # 信号的总能量 (振幅的平方和)，加上 1e-8 防止除以 0
        total_energy = np.sum(fft_vals**2) + 1e-8
        
        # 提取 0-1Hz 频段的能量占比
        mask_0_1 = (freqs >= 0) & (freqs < 1)
        energy_0_1 = np.sum(fft_vals[mask_0_1]**2) / total_energy    

        features.append([rms, zcr, ptp, crest, centroid, energy_0_1])
    return np.array(features)

# ==========================================
# 新增：严谨的时间序列划分函数 (平替 train_test_split)
# ==========================================
def chronological_split(X, y, test_size=0.2):
    X_train, X_test, y_train, y_test = [], [], [], []
    
    # 找到所有的类别 (0: light rain, 1: moderate rain, 2: heavy rain)
    classes = np.unique(y)
    
    for cls in classes:
        # 找出当前类别所有数据的索引
        idx = np.where(y == cls)[0]
        
        # 计算切分点
        split_point = int(len(idx) * (1 - test_size))
        
        # 按时间顺序切分前 80% 和后 20%
        train_idx = idx[:split_point]
        test_idx = idx[split_point:]
        
        # 将切分好的数据加入列表
        X_train.extend(X[train_idx])
        y_train.extend(y[train_idx])
        
        X_test.extend(X[test_idx])
        y_test.extend(y[test_idx])
        
    return np.array(X_train), np.array(X_test), np.array(y_train), np.array(y_test)

# ==========================================
# 模型训练
# ==========================================
X_raw, y = load_and_slice_data(FILE_PATHS)
X_features = extract_time_domain_features(X_raw)
X_train, X_test, y_train, y_test = chronological_split(X_features, y, test_size=0.2)

print("开始训练随机森林模型...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
print(f"随机森林 测试集准确率: {accuracy_score(y_test, y_pred):.4f}")

# ==========================================
# 2. 全方位模型评估
# ==========================================
print("\n" + "="*40)
print("模型综合评估报告")
print("="*40)

# 1. 准确率
acc = accuracy_score(y_test, y_pred)
print(f"整体准确率 (Accuracy): {acc*100:.2f}%\n")

# 2. 详细分类报告 (包含精确率、召回率、F1)
print("详细分类指标报告 (Classification Report):")
print(classification_report(y_test, y_pred, target_names=TARGET_NAMES))

# ==========================================
# 3. 结果可视化：混淆矩阵与真实预测对比图
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(10, 3))

# 图1：绘制混淆矩阵 (Confusion Matrix)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES)
axes[0].set_title('Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# 图2：绘制 len(y_test) 个随机测试样本的 真实 vs 预测 对比图
samples_to_show = len(y_test)

# 核心修改：随机抽取 len(y_test) 个索引，确保涵盖三种雨况
# np.random.seed(42) # 保证每次画出的随机图一致
# random_indices = np.random.choice(len(y_test), samples_to_show, replace=False)
# random_indices.sort() # 将抽取的索引排序，让散点图在视觉上保持一定的时序连贯性

x_axis = np.arange(samples_to_show)

axes[1].scatter(x_axis, y_test, color='blue', label='Actual', alpha=0.5, s=30)
axes[1].scatter(x_axis, y_pred, color='red', marker='x', label='Predicted', s=30)
axes[1].set_yticks([0, 1, 2])
axes[1].set_yticklabels(TARGET_NAMES)
axes[1].set_title(f'Actual vs. Predicted')
axes[1].set_xlabel('Test Sample Index')
axes[1].legend()

plt.tight_layout()
plt.savefig('rf_evaluation_results.jpg', dpi=300)
plt.show()

print("评估结果图像已保存为 'rf_evaluation_results.jpg'")

# # ==========================================
# # 预测新数据接口
# # ==========================================
# def predict_new_data(new_file_path):
#     df = pd.read_excel(new_file_path)
#     new_voltage = df.iloc[:, 1].values if len(df.columns) >= 2 else df.iloc[:, 0].values
#     new_voltage = new_voltage - np.mean(new_voltage)
    
#     window_pts = int(WINDOW_SEC * FS)
#     segments = [new_voltage[i : i + window_pts] for i in range(0, len(new_voltage) - window_pts + 1, int(0.5 * FS))]
    
#     feats = extract_time_domain_features(np.array(segments))
#     preds = rf_model.predict(feats)
    
#     final_pred_idx = np.argmax(np.bincount(preds))
#     print(f"\n[随机森林] 文件 {new_file_path} 预测结果: {INV_LABEL_MAP[final_pred_idx]}")

# # predict_new_data('your_new_test_file.xlsx')