import pandas as pd
import numpy as np
import openpyxl
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from tqdm import tqdm  # 确保导入进度条库
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from util.Embed import Endogenous_embedding, Exogenous_embedding
from layers.crossattention import IndependentCrossAttention
from layers.SelfAttention import FullAttention, AttentionLayer,MultivariateAttention
from layers.Enc import FFN, EncoderLayer
from util.data_process import (
    standardize_by_row,apply_scaler, roll_split_exogen, roll_split_endogen,
    roll_split_y, roll_split_exo_to_lag_p, build_ts_dataloaders  # 新增build_ts_dataloaders
)
from util.evaluation import load_best_params, evaluate_best_model
from models.CrosstimeFormer_ica1 import Model
from util.Ctraining import HyperparameterConfig, Configs,hyperparameter_tuning
from util.metrics import get_pred_true_metrics
from util.plot import plot_comparison
# =====================初始参数假设=====================
#patch_size
p=4
#lag_size
lag=12
#embedding 维度
d_model=128
#预测窗口长度
L=1
#独立注意力机制的头数
in_head=1
#训练集比例
train_size=0.6
# =====================数据文件读取====================
file_name='D:/大学生活/RA-机器学习/CrosstimeFormer/Dataset/all_datasets/all_datasets/industry.xlsx'
df=pd.read_excel(file_name)

#核心预测行业
industry_endogen='产值_999'
df=df.loc[:,df.columns.str.contains('产值',case=False)]
#内生变量列
df_endogen=df.loc[:, df.columns.str.contains(industry_endogen, case=False)]
df_endogen=df_endogen.T

#外生变量列
columns_to_drop = df.columns[df.columns.str.contains(industry_endogen, case=False)]
df_exogen = df.drop(columns=columns_to_drop)
df_exogen = df_exogen.T

# =====================标准化执行=====================
total_exo_cols=df_exogen.shape[1]
split_index_exo=int(total_exo_cols*train_size)
df_exogen_train=df_exogen.iloc[:, :split_index_exo]


_, exo_scaler = standardize_by_row(df_exogen_train)
exo_scaled=apply_scaler(df_exogen,exo_scaler).T
endo_scaled=df_endogen.values
print("\n标准化后外生数组形状：", exo_scaled.shape)
print("标准化后内生数组形状：", endo_scaled.shape)

# =====================切分执行=====================
exo_patches = roll_split_exogen(exo_scaled, win_len=p+lag-1)
endo_patches = roll_split_endogen(endo_scaled, lag=lag, win_len=p)
y_patches= roll_split_y(endo_scaled, lag=lag,win_len=p,L=L)

# 验证patch数量一致
print(f"\n外生patch数量：{len(exo_patches)}")
print(f"内生patch数量：{len(endo_patches)}")
print(f"y patch数量：{len(y_patches)}")
assert len(exo_patches) == len(endo_patches), "外生/内生patch数量不匹配！"
print(y_patches[0])
print(endo_patches[0],endo_patches[1])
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
if choice == "2":
        # 运行超参数调优
        _,_,save_dir=hyperparameter_tuning(endo_array, exo_split_array, y_array,p=p,L=L,in_head=in_head,
                         search_mode='random', n_trials=50,name='industry_ica1')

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


# 3. 调用顶层函数执行评估（传入scaler）
final_result = evaluate_best_model(
         save_dir=save_dir,
         train_loader=train_loader,
         val_loader=val_loader,
         test_loader=test_loader,
         epochs=100,
         patience=10
     )
