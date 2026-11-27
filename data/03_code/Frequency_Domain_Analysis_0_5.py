import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 准备文件字典，包含文件名和它对应的采集时长(秒)
files = {
    'heavy rain': ('./data_steel/heavy_steel.xlsx', 1800),
    'moderate rain': ('./data_steel/moderate_steel.xlsx', 1800),
    'light rain': ('./data_steel/light_steel.xlsx', 1800)    
}
colors = {'heavy rain': 'red', 'moderate rain': 'orange', 'light rain': 'blue'}

# 设置中文字体（确保你电脑有该字体，否则可改为英文字符）
# plt.rcParams['font.sans-serif'] = ['SimHei'] 
# plt.rcParams['axes.unicode_minus'] = False

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
# 用来正常显示坐标轴上的负号（避免负号变成方块）
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['xtick.labelsize'] = 24
plt.rcParams['ytick.labelsize'] = 24

fig, axes = plt.subplots(3, 1, figsize=(10, 12))
plt.subplots_adjust(hspace=0.6)

results = []

for i, (label, (file, duration)) in enumerate(files.items()):
    df = pd.read_excel(file)
    
    # 获取电压信号并去均值化（去除直流分量，这是做FFT前的标准操作）
    if len(df.columns) >= 2:
        voltage = df.iloc[:, 1].values
    else:
        voltage = df.iloc[:, 0].values
    voltage_centered = voltage - np.mean(voltage)
    
    N = len(voltage_centered)
    fs = N / duration  # 计算采样频率 (Hz)
    
    # 1. 快速傅里叶变换 (FFT)
    # np.fft.rfft 是专门用来处理实数信号的FFT，只计算正频率部分
    fft_vals = np.fft.rfft(voltage_centered)
    # 生成对应的频率轴
    freqs = np.fft.rfftfreq(N, d=1/fs)
    
    # 计算归一化振幅
    amp = np.abs(fft_vals) / N
    
    # ================= 新增/修改的部分 =================
    # 创建一个布尔掩码，只保留 0 到 5Hz 范围内的数据
    mask_5hz = (freqs >= 0) & (freqs <= 5)
    
    # 将频率和振幅数组截取为只包含 0-5Hz 的部分
    freqs_5hz = freqs[mask_5hz]
    amp_5hz = amp[mask_5hz]
    
    # 2. 计算 0-5Hz 范围内的频谱质心 (Spectral Centroid)
    # 公式: sum(频率 * 振幅) / sum(振幅)
    amp_sum = np.sum(amp_5hz)
    if amp_sum > 0:
        centroid = np.sum(freqs_5hz * amp_5hz) / amp_sum
    else:
        centroid = 0
    # ===================================================

    # ================= 添加代码开始：计算频谱扩展度 Spectral Spread =================
    # 根据 Peeters 报告中的定义，频谱扩展度是频率相对于谱质心的加权标准差
    # 公式: sqrt( sum((频率 - 谱质心)^2 * 振幅) / sum(振幅) )
    # 这里计算的是 0-5Hz 局部频段内的频谱扩展度
    if amp_sum > 0:
        spectral_spread = np.sqrt(
            np.sum(((freqs_5hz - centroid) ** 2) * amp_5hz) / amp_sum
        )
    else:
        spectral_spread = 0
        
    results.append({
        'Rain Condition': label,
        'Sampling Rate (Hz)': round(fs, 2),
        'Spectral Centroid (0-5Hz)': round(centroid, 2),
        'Spectral Spread (0-5Hz)': round(spectral_spread, 2)
    })
    
    # 3. 绘制频谱图 (仅绘制 0-5Hz 的数据)
    axes[i].plot(freqs_5hz, amp_5hz, color=colors[label], linewidth=1)
    axes[i].set_title(f'Spectrum diagram of the 0-5Hz band during {label} (local centroid: {centroid:.2f}Hz)', fontsize=24,fontweight='bold')
    axes[i].set_xlabel('Frequency (Hz)', fontsize=24)
    axes[i].set_ylabel('Amplitude', fontsize=24)
    axes[i].set_xlim(0., 5) # 强制设定 X 轴的显示范围为 0-5
    axes[i].set_ylim(0, 0.5) # 强制设定 Y 轴的显示范围为 0-0.5
    axes[i].set_xticks(np.arange(0, 5, 1))
    axes[i].set_yticks(np.arange(0, 0.5, 0.1))

    axes[i].grid(True, linestyle='--', alpha=0.6)

# 保存图片并展示表格
plt.savefig('rain_spectrum_0_5Hz.jpg', dpi=150, bbox_inches='tight')
plt.show()

res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))