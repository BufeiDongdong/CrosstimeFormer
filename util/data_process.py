# 必须导入函数中用到的库（函数的运行依赖，缺一不可）
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.utils.data as data
# ===================== 标准化函数 =====================
def standardize_by_row(df):
    df_T = df.T
    scaler = StandardScaler()
    df_T_scaled = scaler.fit_transform(df_T)
    df_scaled = df_T_scaled.T
    return df_scaled, scaler

def apply_scaler(df,scaler):
    df_T=df.T
    df_scaled=scaler.transform(df_T)
    return df_scaled


# ===================== 切分函数 =====================
def roll_split_exogen(arr, win_len):
    """
    外生变量滚动切分：列方向切分，窗口长度win_len=p+lag，步长1
    arr: 外生变量数组（variate×time）
    win_len: 窗口长度（p+lag）
    返回：patch列表，每个patch形状=(variate, win_len)
    """
    variate, time = arr.shape
    n_patches = time - win_len + 1
    if n_patches <= 0:
        raise ValueError(f"时间步{time}小于窗口长度{win_len}，无法切分！")
    exo_patches = []
    for i in range(n_patches):
        patch = arr[:, i:i + win_len]
        exo_patches.append(patch)
    return exo_patches


def roll_split_endogen(arr, lag, win_len):
    """
    内生变量滚动切分：从第lag列开始，列方向切分，窗口长度win_len=p，步长1
    arr: 内生变量数组（endo_var×time）
    lag: 滞后阶数（起始列索引）
    win_len: 窗口长度（p）
    返回：patch列表，每个patch形状=(endo_var, win_len)
    """
    endo_var, time = arr.shape
    remaining_time = time - lag + 1
    n_patches = remaining_time - win_len + 1
    if n_patches <= 0:
        raise ValueError(f"剩余时间步{remaining_time}小于窗口长度{win_len}，无法切分！")
    endo_patches = []
    for i in range(n_patches):
        patch = arr[:, (lag + i - 1):(lag + i - 1 + win_len)]
        endo_patches.append(patch)
    return endo_patches


def roll_split_y(arr, lag, win_len, L):
    endo_var, time = arr.shape
    remaining_time = time - lag + 1 - win_len
    n_patches = remaining_time - L + 1
    y_patches = []
    for i in range(n_patches):
        patch = arr[:, (lag + i - 1 + win_len):(lag + i - 1 + L + win_len)]
        y_patches.append(patch)
    return y_patches


# ===================== 外生patch二次切分函数 =====================
def roll_split_exo_to_lag_p(exo_patches_list, p, lag):
    """
    将外生patch列表（每个元素shape=(variate, p+lag)）二次切分为 (batch, variate, lag, p)
    参数：
        exo_patches_list: 原有外生patch列表，len=batch，每个元素shape=(variate, p+lag)
        p: 内生窗口长度
        lag: 滞后阶数（切出的窗口数）
    返回：
        exo_split_array: 二次切分后的数组，shape=(batch, variate, lag, p)
    """
    batch_size = len(exo_patches_list)
    variate = exo_patches_list[0].shape[0]
    exo_array = np.array(exo_patches_list)  # shape=(batch, variate, p+lag)

    # 初始化输出数组：(batch, variate, lag, p)
    exo_split_array = np.zeros((batch_size, variate, lag, p))

    # 遍历每个批次、每个变量，滚动切分
    for b in range(batch_size):
        for v in range(variate):
            seq = exo_array[b, v, :]
            for l in range(lag):
                exo_split_array[b, v, l, :] = seq[l: l + p]

    return exo_split_array


# ===================== 新增：空时间特征生成函数 =====================
def generate_empty_mark(shape, dtype=torch.float32):
    """生成空的时间特征矩阵（全0，适配模型mark输入）"""
    return torch.zeros(shape, dtype=dtype)


# ===================== 新增：自定义时序Dataset类 =====================
class TimeSeriesDataset(Dataset):
    """
    自定义时序数据集类，适配内生+外生变量输入
    输入：endo_tensor (总时间步,1,4), exo_tensor (总时间步,38,12,4), y_tensor (总样本数, L)
    输出：每个样本 (x_endog, x_mark_endog, x_exog, x_mark_exog, y)
    """

    def __init__(self, endo_data, exo_data, y_data, seq_len, pred_len):
        self.endo_data = endo_data
        self.exo_data = exo_data
        self.y_data = y_data
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.total_samples = len(y_data)  # 有效样本数=总时间步-PRED_LEN

        # 严格验证数据长度匹配，避免维度错误
        assert self.total_samples == endo_data.shape[0] - pred_len, \
            f"y样本数({self.total_samples})需等于内生变量总时间步({endo_data.shape[0]}) - 预测长度({pred_len})"

    def __len__(self):
        """返回总有效样本数"""
        return self.total_samples

    def __getitem__(self, idx):
        """按索引取样本，严格适配模型输入形状"""
        # 取单个时间步内生变量：(1,4)
        x_endog = self.endo_data[idx, :, :]
        # 生成内生空时间特征：(1,4)（匹配内生特征维度）
        x_mark_endog = generate_empty_mark((1, 4), dtype=torch.float32)
        # 取单个时间步外生变量：(38,12,4)
        x_exog = self.exo_data[idx, :, :, :]
        # 生成外生空时间特征：(38,12,4)（匹配外生特征维度）
        x_mark_exog = generate_empty_mark((38, 12, 4), dtype=torch.float32)
        # 取标签并reshape：(L,) → (1, PRED_LEN)，适配模型输出
        y = self.y_data[idx].reshape(1, -1)

        return x_endog, x_mark_endog, x_exog, x_mark_exog, y


# ===================== 新增：DataLoader构建主函数（一键调用核心） =====================
def build_ts_dataloaders(
        endo_array, exo_split_array, y_array,
        seq_len, pred_len,
        batch_size=32, train_ratio=0.6,val_ratio=0.2,
        shuffle_train=True, drop_last_train=True
):
    """
    一站式构建时序数据的训练/验证DataLoader
    输入：
        endo_array: 预处理后的内生数组 (n_samples, 1, 4)
        exo_split_array: 二次切分后的外生数组 (n_samples, 38, 12, 4)
        y_array: 预处理后的y数组 (n_samples, L)
        seq_len: 模型输入序列长度（configs.seq_len）
        pred_len: 模型预测长度（configs.pred_len）
        batch_size: 批次大小，默认32
        val_ratio: 验证集比例，默认0.2
        shuffle_train: 训练集是否打乱，默认True
        drop_last_train: 训练集是否丢弃不完整批次，默认True
    输出：
        train_loader: 训练集DataLoader
        val_loader: 验证集DataLoader
        full_dataset: 完整数据集（可选，用于查看样本数）
    """
    # 步骤1：numpy数组转为torch.float32张量（适配模型）
    endo_tensor = torch.tensor(endo_array, dtype=torch.float32)
    exo_tensor = torch.tensor(exo_split_array, dtype=torch.float32)
    y_tensor = torch.tensor(y_array, dtype=torch.float32)

    # 步骤2：初始化完整自定义数据集
    full_dataset = TimeSeriesDataset(
        endo_data=endo_tensor,
        exo_data=exo_tensor,
        y_data=y_tensor,
        seq_len=seq_len,
        pred_len=pred_len
    )

    # 步骤3：按比例划分训练/验证集
    train_size = int(train_ratio * len(full_dataset))
    val_size = int(val_ratio * len(full_dataset))
    train_dataset=data.Subset(full_dataset, range(0, train_size))
    val_dataset = data.Subset(full_dataset, range(train_size, train_size+val_size))
    test_size=int((1-val_ratio-train_ratio)*len(full_dataset))
    test_dataset=data.Subset(full_dataset,range(train_size+val_size,train_size+val_size+test_size))
    # 步骤4：构建训练/验证DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        drop_last=drop_last_train
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )
    return train_loader, val_loader, test_loader,full_dataset

    # 5. 创建时序序列
def create_sequences(data,SEQ_LEN,PRED_LEN):
        sequences, targets, time_stamps = [], [], []
        for i in range(len(data) - SEQ_LEN - PRED_LEN + 1):
            seq = data[i:i+SEQ_LEN]
            target = data[i+SEQ_LEN:i+SEQ_LEN+PRED_LEN]
            sequences.append(seq)
            targets.append(target)
        return np.array(sequences), np.array(targets)

