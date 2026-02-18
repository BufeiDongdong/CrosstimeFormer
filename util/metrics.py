# ===================== 基础库导入（仅依赖numpy/torch，无自定义模块） =====================
import numpy as np
import torch


# ===================== 补全缺失：行维度逆标准化函数（与data_process.standardize_by_row严格对应） =====================
def inverse_standardize_by_row(scaled_array, scaler):
    """
    行维度逆标准化（恢复原始尺度），与util.data_process.standardize_by_row完全对应
    Args:
        scaled_array: 标准化后的数组/张量 (n_samples, ...)，支持任意维度
        scaler: 标准化时使用的sklearn.StandardScaler实例（从data_process中传递）
    Returns:
        original_array: 逆标准化后的原始尺度数组 (与scaled_array同形状)
    """
    # 处理张量输入：转为numpy
    if isinstance(scaled_array, torch.Tensor):
        scaled_array = scaled_array.detach().cpu().numpy()

    # 适配任意维度：展平为2维（行=样本/时间步，列=特征），逆标准化后恢复原形状
    orig_shape = scaled_array.shape
    # 展平规则：保留最后一维为特征，其余展平为行（与standardize_by_row对齐）
    scaled_2d = scaled_array.reshape(-1, orig_shape[-1])
    # 逆标准化
    original_2d = scaler.inverse_transform(scaled_2d)
    # 恢复原始形状
    original_array = original_2d.reshape(orig_shape)

    return original_array


# ===================== 基础指标计算函数（MAPE/MAE/RMSE，原始尺度） =====================
def calculate_metrics(y_true, y_pred, epsilon=1e-3):
    """
    计算时间序列预测核心指标（MAPE/MAE/RMSE），自动处理张量/numpy，返回原始尺度指标
    Args:
        y_true: 真实值，支持torch.Tensor/np.ndarray，任意维度
        y_pred: 预测值，支持torch.Tensor/np.ndarray，与y_true同形状
        epsilon: MAPE防除零小值，避免真实值为0时除以零错误
    Returns:
        dict: 包含mape(百分比, 保留4位)、mae(保留6位)、rmse(保留6位)的指标字典
    """
    # 张量转numpy（若输入为张量）
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    # 展平数据（适配任意维度：3维/2维/1维）
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()

    # MAPE（百分比，原始尺度）- 防除零处理
    y_true_safe = np.where(np.abs(y_true_flat) < epsilon, epsilon, y_true_flat)
    mape = np.mean(np.abs((y_true_flat - y_pred_flat) / y_true_safe)) * 100
    # MAE（原始尺度）
    mae = np.mean(np.abs(y_true_flat - y_pred_flat))
    # RMSE（原始尺度）
    rmse = np.sqrt(np.mean((y_true_flat - y_pred_flat) ** 2))

    # 保留小数位数，返回字典
    return {
        "mape": round(mape, 4),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6)
    }


# ===================== 批量预测-真实值指标计算（带反标准化，适配模型DataLoader） =====================
def get_pred_true_metrics(model, dataloader, device, max_sample_num, scaler):
    """
    从DataLoader中批量获取模型预测值/真实值，反标准化后计算平均指标（加权批次大小）
    支持限制样本数（用于绘图），返回展平的预测/真实值（原始尺度）+ 平均指标
    Args:
        model: 训练好的CrosstimeFormer模型实例
        dataloader: 验证/测试集DataLoader（util.data_process.build_ts_dataloaders生成）
        device: 模型运行设备（cuda/cpu）
        max_sample_num: 最大返回样本数（用于绘图，避免数据量过大）
        scaler: 内生变量的StandardScaler实例（从data_process.standardize_by_row获取）
    Returns:
        pred_flat: 展平的预测值（原始尺度，长度=actual_sample_num）
        true_flat: 展平的真实值（原始尺度，长度=actual_sample_num）
        avg_metrics: 批次加权平均指标字典（mape/mae/rmse）
        actual_sample_num: 实际返回的样本数（≤max_sample_num）
    """
    model.eval()
    # 存储标准化后的预测/真实值（用于后续整体反标准化）
    all_pred_scaled, all_true_scaled = [], []
    # 批次加权累加指标（避免小批次影响平均）
    total_metrics = {"mape": 0.0, "mae": 0.0, "rmse": 0.0}
    total_samples = 0

    with torch.no_grad():  # 关闭梯度，提升速度+节省显存
        for batch in dataloader:
            if batch is None:
                continue
            # 解包批次数据并迁移到设备
            x_endog, x_mark_endog, x_exog, x_mark_exog, y = [d.to(device) for d in batch]

            # 模型预测（标准化后的输出）
            outputs_scaled = model(x_endog, x_mark_endog, x_exog, x_mark_exog)

            # 保存标准化后的预测/真实值（用于整体反标准化）
            all_pred_scaled.append(outputs_scaled.cpu().numpy())
            all_true_scaled.append(y.cpu().numpy())

            # 单批次反标准化（计算批次指标）
            y_original = inverse_standardize_by_row(y, scaler)
            outputs_original = inverse_standardize_by_row(outputs_scaled, scaler)

            # 计算当前批次指标并加权累加
            batch_metrics = calculate_metrics(y_original, outputs_original)
            batch_size = y.size(0)
            total_metrics["mape"] += batch_metrics["mape"] * batch_size
            total_metrics["mae"] += batch_metrics["mae"] * batch_size
            total_metrics["rmse"] += batch_metrics["rmse"] * batch_size
            total_samples += batch_size

    # 合并所有批次的标准化数据，整体反标准化（恢复原始尺度）
    pred_scaled = np.concatenate(all_pred_scaled, axis=0)
    true_scaled = np.concatenate(all_true_scaled, axis=0)
    pred_original = inverse_standardize_by_row(pred_scaled, scaler)
    true_original = inverse_standardize_by_row(true_scaled, scaler)

    # 展平数据（适配3维输入，取第一个特征维度，与原逻辑一致）
    if len(pred_original.shape) == 3:
        pred_flat = pred_original[:, :, 0].flatten()  # 3维→2维→展平
        true_flat = true_original[:, :, 0].flatten()
    else:
        pred_flat = pred_original.flatten()
        true_flat = true_original.flatten()

    # 限制返回样本数（适配绘图，避免数据量过大）
    actual_sample_num = min(len(pred_flat), max_sample_num)
    pred_flat = pred_flat[:actual_sample_num]
    true_flat = true_flat[:actual_sample_num]

    # 计算批次加权平均指标（总指标/总样本数）
    avg_metrics = {k: round(v / total_samples, 6) for k, v in total_metrics.items()}

    return pred_flat, true_flat, avg_metrics, actual_sample_num