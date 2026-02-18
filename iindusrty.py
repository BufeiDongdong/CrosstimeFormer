#导入相关的库
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from util.Embed import DataEmbedding_inverted
from torch.utils.data import DataLoader, TensorDataset,Subset
import matplotlib.pyplot as plt
import sys
import os
from tqdm import tqdm
from util.itraining import hyperparameter_tuning,TSXYDataset
from util.ievaluation import load_best_params,evaluate_best_model
from util.data_process import (
    standardize_by_row,apply_scaler, roll_split_exogen, roll_split_endogen,
    roll_split_y, roll_split_exo_to_lag_p, build_ts_dataloaders,create_sequences  # 新增build_ts_dataloaders
)
#patch_size
SEQ_LEN=4
#embedding 维度
d_model=128
#预测窗口长度
PRED_LEN=1
#训练集比例
train_ratio=0.6
val_ratio=0.2
test_ratio=0.2
#核心预测行业
industry_endogen='产值_999'

file_name='D:/大学生活/RA-机器学习/CrosstimeFormer/Dataset/all_datasets/all_datasets/industry.xlsx'
df=pd.read_excel(file_name)

df=df.loc[:,df.columns.str.contains('产值',case=False)]
# ========== 修改1：计算核心行业对应的列索引（关键） ==========
target_col_idx = df.columns.get_loc(industry_endogen)
print(f"✅ 核心预测行业'{industry_endogen}'对应的列索引：{target_col_idx}")

X, y= create_sequences(df,SEQ_LEN=SEQ_LEN,PRED_LEN=PRED_LEN)
print(f"生成序列后X形状（样本数, 序列长, 行业数）：{X.shape}")
print(f"生成序列后y形状（样本数, 序列长, 行业数）：{y.shape}")

print("请选择运行模式:")
print("1. 单次训练 (使用默认配置)")
print("2. 超参数调优 (搜索最佳配置)")

choice = input("输入选择 (1或2, 默认1): ") or "1"
if choice == "2":
        # 运行超参数调优
        _,_,save_dir=hyperparameter_tuning(X, y, search_mode='random', n_trials=50, epochs=100, patience=10,
                          val_ratio=0.2, seed=42, name='iTransformer_industry')
extract_params = load_best_params(save_dir)
best_config = extract_params['best_config']
batch_size = best_config['batch_size']  # 从最优超参中读取batch_size，不再硬编码
print(f"✅ 从最优超参中提取到batch_size：{batch_size}")

full_dataset = TSXYDataset(X, y)
full_size = len(full_dataset)
train_size = int(0.6 * full_size)
val_size = int(0.2 * full_size)
test_size = full_size - train_size - val_size

# 顺序索引
train_indices = list(range(train_size))
val_indices = list(range(train_size, train_size + val_size))
test_indices = list(range(train_size + val_size, full_size))

# 构造数据集
train_dataset = Subset(full_dataset, train_indices)
val_dataset = Subset(full_dataset, val_indices)
test_dataset = Subset(full_dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
# 5. 调用评估函数（替换为你的超参调优结果保存目录）
final_result = evaluate_best_model(
        save_dir=save_dir,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        target_col_idx=target_col_idx,  # 新增：传递核心行业索引
        industry_endogen=industry_endogen,
        epochs=100,
        patience=10
    )