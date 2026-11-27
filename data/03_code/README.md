# main1125 源代码

| 论文对应内容 | 代码文件 |
| --- | --- |
| 图 2 时域波形 | plot_rain_signals.py |
| 表 3 时域统计 | Time_Domain_Analysis.py |
| 图 3 和表 4 的 0–5 Hz 频谱、质心和谱宽 | Frequency_Domain_Analysis_0_5.py |
| 图 4 的 STFT 与 16 频带 Mel 功率谱 | fig4_mel_revision_20261116/plot_stft_mel.py |
| 图 5、表 5 的 RF | unified_comparison_20261104/run_comparison.py 的 rf 分支；手工特征来自 task1_random_forest.py |
| 图 6、表 6 的 SVM | 同一统一评估脚本的 svm 分支；与 RF 共用手工特征，标准化仅用训练段拟合 |
| 图 7、表 7 的 2D-ResNet | 同一统一评估脚本的 2d_resnet 分支；Mel 输入和网络来自 task3_resnet.py |
| 图 8、表 8 的 1D-ResNet | 同一统一评估脚本的 1d_resnet 分支；原始波形输入和网络来自 task3_1dcnn.py |

统一评估使用随代码归档的 config.json，以及 hyperparameter_search/common/tuning_utils.py 中的 RF/SVM 参数网格。task2_svm.py 是运行记录中校验过的原始快照，最终 SVM 的训练、验证和预测入口是 run_comparison.py。unified_comparison_20261104/audit 中保存原运行的代码来源、SHA-256 和依赖版本。

时域及频域脚本按当前工作目录读取 data_steel。可从归档的 02_reproduction 读取数据；绘图脚本会把图片写到启动它们的工作目录。四模型脚本按自身位置获取项目根目录。若只使用归档副本运行，可将 04_code 复制到一个临时工作目录，再把 02_reproduction 下的四个 data_* 数据目录复制到代码根目录，与 task1_random_forest.py 同级。统一评估入口用 --model 选择 rf、svm、1d_resnet 或 2d_resnet，用 --material 选择钢、铜、铝或亚克力（steel、Cu、Al、plastic）。原实验的 10 秒窗口、5 秒步长、按时间切分的配置随代码保留。

图 4 脚本先生成 30 分钟正文图，再核对 10 秒输入示例。它沿用原项目布局，读取 data_steel、unified_comparison_20261104/data 中的 steel_sources.json、steel_manifest.csv、steel.npz，以及 mfcc_mel_comparison_20261116/features/steel.npz 中的 Mel 缓存。该脚本可在原项目布局运行，缓存位于原项目对应目录。
