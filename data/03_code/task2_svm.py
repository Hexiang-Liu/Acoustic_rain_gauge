import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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
# 数据加载与特征提取 (已同步 Task1 的最新版本)
# ==========================================
def load_and_slice_data(file_paths):
    print("正在加载并切分数据 (SVM)...")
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
        voltage = voltage - np.mean(voltage)
        
        for start in range(0, len(voltage) - window_pts + 1, step_pts):
            X_raw.append(voltage[start : start + window_pts])
            y.append(LABEL_MAP[label_name])
            
    return np.array(X_raw), np.array(y)

def extract_time_domain_features(segments):
    features = []
    for seg in segments:
        # 1. 时域特征
        rms = np.sqrt(np.mean(seg**2))
        zcr = len(np.where(np.diff(np.sign(seg)))[0]) / len(seg)
        ptp = np.max(seg) - np.min(seg)
        crest = np.max(np.abs(seg)) / (rms + 1e-8)
        
        # 2. 频域特征 (极其重要：频谱质心)
        fft_vals = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(len(seg), d=1/FS)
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
# 严谨的时间序列划分函数 (已同步 Task1)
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
# 模型训练 (注意包含了 StandardScaler)
# ==========================================
X_raw, y = load_and_slice_data(FILE_PATHS)

if len(X_raw) == 0:
    raise ValueError("🚨 严重错误：没有加载到任何数据！请检查路径。")

# 提取特征
X_features = extract_time_domain_features(X_raw)

# 使用自定义的严谨时序划分法
X_train, X_test, y_train, y_test = chronological_split(X_features, y, test_size=0.2)
print(f"数据处理完毕！训练集: {len(X_train)} 个样本，测试集: {len(X_test)} 个样本")

# ⚠️ SVM 的灵魂步骤：特征标准化
scaler = StandardScaler()
# 仅使用训练集进行 fit (计算均值和方差)，防止测试集信息泄露
X_train_scaled = scaler.fit_transform(X_train) 
# 使用训练集的标准去缩放测试集
X_test_scaled = scaler.transform(X_test)

print("开始训练 SVM 模型...")
# 使用径向基核函数(RBF)，它在处理非线性边界(如中雨和小雨的模糊地带)时比线性模型强
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)

y_pred = svm_model.predict(X_test_scaled)

# ==========================================
# 全方位模型评估可视化 (已同步 Task1 最新修复版)
# ==========================================
print("\n" + "="*40)
print("模型综合评估报告 (SVM)")
print("="*40)

acc = accuracy_score(y_test, y_pred)
print(f"SVM 整体测试集准确率 (Accuracy): {acc*100:.2f}%\n")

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

# 图2：随机抽取 100 个样本的真实与预测对比 (修复了只显示小雨的Bug)
samples_to_show = len(y_test) 
# np.random.seed(42) # 保证每次随机抽取的点一样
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
plt.savefig('svm_evaluation_results.jpg', dpi=300)
plt.show()

print("评估结果图像已保存为 'svm_evaluation_results.jpg'")

# ==========================================
# 预测新数据接口演示 (被注释)
# ==========================================
# def predict_new_data(new_file_path):
#     df = pd.read_excel(new_file_path)
#     new_voltage = df.iloc[:, 1].values if len(df.columns) >= 2 else df.iloc[:, 0].values
#     new_voltage = new_voltage - np.mean(new_voltage)
#     
#     window_pts = int(WINDOW_SEC * FS)
#     segments = [new_voltage[i : i + window_pts] for i in range(0, len(new_voltage) - window_pts + 1, int(0.5 * FS))]
#     
#     feats = extract_time_domain_features(np.array(segments))
#     # ⚠️ 注意：预测新数据时，也必须使用上面训练好的 scaler 进行标准化！
#     feats_scaled = scaler.transform(feats)
#     preds = svm_model.predict(feats_scaled)
#     
#     final_pred_idx = np.argmax(np.bincount(preds))
#     print(f"\n[SVM] 文件 {new_file_path} 预测结果: {INV_LABEL_MAP[final_pred_idx]}")