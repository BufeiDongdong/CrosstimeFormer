import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time  # 🔥 新增：导入时间库
from tqdm import tqdm  # 确保导入进度条库
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from util.Embed import Endogenous_embedding, Exogenous_embedding
from layers.crossattention import IndependentCrossAttention
from layers.SelfAttention import FullAttention, AttentionLayer, MultivariateAttention
from layers.Enc import FFN, EncoderLayer
from util.data_process import (
    standardize_by_row, apply_scaler, roll_split_exogen, roll_split_endogen,
    roll_split_y, roll_split_exo_to_lag_p, build_ts_dataloaders  # 新增build_ts_dataloaders
)
from util.evaluation import load_best_params, evaluate_best_model
from models.CrosstimeFormer import Model
from util.Ctraining import HyperparameterConfig, Configs, hyperparameter_tuning
from util.metrics import get_pred_true_metrics
from util.plot import plot_comparison


# 🔥 新增：时间格式化函数（把秒转成 时:分:秒，更易读）
def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# =====================初始参数假设=====================
# patch_size
p = 30
# lag_size
lag = 12
# embedding 维度
d_model = 128
# 预测窗口长度
L = 10
# 独立注意力机制的头数
in_head = 1
# 训练集比例
train_size = 0.6
# =====================数据文件读取====================
file_name = 'D:/大学生活/RA-机器学习/CrosstimeFormer/Dataset/all_datasets/all_datasets/traffic/traffic.csv'
df = pd.read_csv(file_name)
df = df.head(7000)
# 核心预测行业
industry_endogen = 'OT'

# 内生变量列
df_endogen = df.loc[:, df.columns.str.contains(industry_endogen, case=False)]
df_endogen = df_endogen.T

# 外生变量列
columns_to_drop = df.columns[df.columns.str.contains(industry_endogen, case=False)]
df_exogen = df.drop(columns=columns_to_drop)
df_exogen = df_exogen.drop(columns=['date']).T

# =====================标准化执行=====================
total_exo_cols = df_exogen.shape[1]
split_index_exo = int(total_exo_cols * train_size)
df_exogen_train = df_exogen.iloc[:, :split_index_exo]

_, exo_scaler = standardize_by_row(df_exogen_train)
exo_scaled = apply_scaler(df_exogen, exo_scaler).T
endo_scaled = df_endogen.values
print("\n标准化后外生数组形状：", exo_scaled.shape)
print("标准化后内生数组形状：", endo_scaled.shape)

# =====================切分执行=====================
exo_patches = roll_split_exogen(exo_scaled, win_len=p + lag - 1)
endo_patches = roll_split_endogen(endo_scaled, lag=lag, win_len=p)
y_patches = roll_split_y(endo_scaled, lag=lag, win_len=p, L=L)

# 验证patch数量一致
print(f"\n外生patch数量：{len(exo_patches)}")
print(f"内生patch数量：{len(endo_patches)}")
print(f"y patch数量：{len(y_patches)}")
assert len(exo_patches) == len(endo_patches), "外生/内生patch数量不匹配！"
print(y_patches[0])
print(endo_patches[0], endo_patches[1])
print(f"\n单个外生patch形状：{exo_patches[0].shape}")
print(f"单个内生patch形状：{endo_patches[-1].shape}")

exo_split_array = roll_split_exo_to_lag_p(exo_patches, p=p, lag=lag)
endo_array = np.array(endo_patches)
y_array = np.array(y_patches)
print(f"✅ 数据预处理完成，外生切分后形状：{exo_split_array.shape}，内生形状：{endo_array.shape}，y形状：{y_array.shape}")

print("请选择运行模式:")
print("1. 单次训练 (使用默认配置)")
print("2. 超参数调优 (搜索最佳配置)")

choice = input("输入选择 (1或2, 默认1): ") or "1"

save_dir = None  # 🔥 新增：初始化save_dir，避免未定义报错
if choice == "2":
    # 🔥 新增：记录超参调优开始时间
    tuning_start_time = time.time()
    print(f"\n🚀 超参数调优开始，当前时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

    # 运行超参数调优（n_trials=1，单次调优）
    _, _, save_dir = hyperparameter_tuning(endo_array, exo_split_array, y_array, p=p, L=L, in_head=in_head,
                                           search_mode='random', n_trials=1, name='traffic')

    # 🔥 新增：记录超参调优结束时间，计算总耗时
    tuning_end_time = time.time()
    tuning_total_time = tuning_end_time - tuning_start_time
    tuning_time_formatted = format_time(tuning_total_time)

    # 🔥 输出超参调优时间（核心需求）
    print("\n" + "=" * 60)
    print("⏱️  超参数调优时间统计（n_trials=1）")
    print("=" * 60)
    print(f"超参调优总耗时：{tuning_total_time:.2f} 秒 → {tuning_time_formatted}")
    print(f"单次超参试验耗时：{tuning_total_time:.2f} 秒 → {tuning_time_formatted}")  # n_trials=1时，总耗时=单次耗时
    print("=" * 60 + "\n")

# 🔥 新增：处理选择1时的情况（避免save_dir未定义）
if save_dir is None:
    # 选择1时，构造默认配置，模拟best_config
    print("\n⚠️  选择单次训练模式，使用默认配置")
    extract_params = {
        'best_config': {
            'seq_len': p,
            'pred_len': L,
            'batch_size': 32
        }
    }
else:
    extract_params = load_best_params(save_dir)  # 提取所有最优参数

best_config = extract_params['best_config']  # 拿到需要的seq_len/pred_len/batch_size等

train_loader, val_loader, test_loader, _ = build_ts_dataloaders(
    endo_array=endo_array,
    exo_split_array=exo_split_array,
    y_array=y_array,
    seq_len=best_config['seq_len'],  # 用提取的最优seq_len
    pred_len=best_config['pred_len'],  # 用提取的最优pred_len
    batch_size=best_config['batch_size'],  # 用提取的最优batch_size
    val_ratio=0.2
)

# 🔥 新增：记录模型评估开始时间
eval_start_time = time.time()
print(f"\n📊 模型评估开始，当前时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

# 调用顶层函数执行评估（传入scaler）
final_result = evaluate_best_model(
    save_dir=save_dir if save_dir is not None else "./traffic",  # 兼容单次训练模式
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    epochs=100,
    patience=10
)

# 🔥 新增：记录模型评估结束时间，计算耗时
eval_end_time = time.time()
eval_total_time = eval_end_time - eval_start_time
eval_time_formatted = format_time(eval_total_time)

# 🔥 输出模型评估时间
print("\n" + "=" * 60)
print("⏱️  模型评估时间统计（epochs=100）")
print("=" * 60)
print(f"模型评估总耗时：{eval_total_time:.2f} 秒 → {eval_time_formatted}")
print("=" * 60 + "\n")

# 🔥 新增：输出完整流程总耗时（可选）
if choice == "2":
    total_process_time = eval_end_time - tuning_start_time
    total_time_formatted = format_time(total_process_time)
    print("\n" + "=" * 60)
    print("📝 完整流程时间统计（超参调优+模型评估）")
    print("=" * 60)
    print(f"完整流程总耗时：{total_process_time:.2f} 秒 → {total_time_formatted}")
    print("=" * 60 + "\n")

# 输出最终结果
print("\n🎯 最终评估结果：", final_result)