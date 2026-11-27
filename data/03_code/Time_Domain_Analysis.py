import pandas as pd
import numpy as np

# 定义文件路径（请替换为你自己电脑里的路径）
files = {
    'Heavy (大雨)': './data_steel/heavy_steel.xlsx',
    'Moderate (中雨)': './data_steel/moderate_steel.xlsx',
    'Light (小雨)': './data_steel/light_steel.xlsx'
}

results = []

for label, file in files.items():
    # 读取 Excel 数据
    df = pd.read_excel(file)
    
    # 假设第二列是电压信号值 (根据你之前的数据结构)
    if len(df.columns) >= 2:
        voltage = df.iloc[:, 1].values
    else:
        voltage = df.iloc[:, 0].values
    
    # 为了避免直流偏移(DC offset)对过零率的影响，将信号去均值化
    voltage_centered = voltage - np.mean(voltage)
    
    # 1. 均方根值 (RMS)
    rms = np.sqrt(np.mean(voltage**2))
    
    # 2. 过零率 (ZCR) - 统计相邻两个数据点符号相反的次数比例
    zero_crossings = np.where(np.diff(np.sign(voltage_centered)))[0]
    zcr = len(zero_crossings) / len(voltage)
    
    # 3. 峰-峰值 (Peak-to-Peak)
    ptp = np.max(voltage) - np.min(voltage)
    
    # 4. 波峰因子 (Crest Factor) = 绝对值的最大值 / RMS
    peak_abs = np.max(np.abs(voltage))
    crest_factor = peak_abs / rms
    
    results.append({
        'Rain Condition': label,
        'RMS (mV)': round(rms, 4),
        'ZCR': round(zcr, 4),
        'Peak-to-Peak (mV)': round(ptp, 4),
        'Crest Factor': round(crest_factor, 4)
    })

# 输出成表格形式查看
res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))