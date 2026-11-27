import pandas as pd
import matplotlib.pyplot as plt
import os

# 设置中文字体，避免中文乱码
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
# plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
# 用来正常显示坐标轴上的负号（避免负号变成方块）
plt.rcParams['axes.unicode_minus'] = False

# 定义文件路径
file_paths = {
    'heavy': './data_steel/heavy_steel.xlsx',
    'moderate': './data_steel/moderate_steel.xlsx',
    'light': './data_steel/light_steel.xlsx'
}

# 创建一个大图，包含三个子图
fig, axes = plt.subplots(3, 1, figsize=(12, 18))

# 颜色映射
colors = {
    'heavy': 'red',
    'moderate': 'orange',
    'light': 'blue'
}

# 标题映射
labels = {
    'heavy': 'heavy rain',
    'moderate': 'moderate rain',
    'light': 'light rain'
}

# 读取并绘制每个文件的数据
for i, (key, file_path) in enumerate(file_paths.items()):
    try:
        # 读取Excel文件
        df = pd.read_excel(file_path)
        
        # 获取数据列（假设第一列是时间或索引，第二列是电压值）
        if len(df.columns) >= 2:
            # 假设第一列是时间或索引，第二列是电压值
            time = df.index  # 使用索引作为时间轴
            voltage = df.iloc[:, 1]  # 第二列作为电压值
        else:
            # 如果只有一列，使用索引作为时间轴，该列作为电压值
            time = df.index
            voltage = df.iloc[:, 0]
        
        # 绘制时域图
        axes[i].plot(time, voltage, color=colors[key], linewidth=1)
        axes[i].set_title(f'Time-domain plot of {labels[key]} acoustic voltage signal', fontsize=24, fontweight='bold')
        axes[i].set_xlabel('Sample index', fontsize=24)
        axes[i].set_ylabel('Voltage (mV)', fontsize=24)
        axes[i].grid(True, linestyle='--', alpha=0.7)
        
        # 设置合适的坐标轴范围
        axes[i].set_xlim(0, 180000)
        axes[i].set_ylim(voltage.min() * 0.9, voltage.max() * 1.1)
        axes[i].tick_params(axis='both', which='major', labelsize=24)
        
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {e}")

# 调整子图之间的间距
plt.tight_layout()

# 保存图形
output_path = 'rain_signal_time_domain.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"图形已保存到: {output_path}")

# 显示图形
plt.show()
