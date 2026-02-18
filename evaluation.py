# ======================================
# evaluation.py - 最优参数提取+模型重训练评估一体化
# 功能：加载final_summary提取最优参数 + 多seed重训练 + 三集评估 + 损失绘图 + 测试指标计算
# 核心修改：1. 训练函数名改为evaluation_train 2. 新增反标准化后计算原始尺度指标
# 调用方式：主程序中导入并调用 evaluate_best_model() 顶层函数（需传入scaler）
# ======================================
import json
import os
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
# 🔴 导入你的反标准化函数（根据实际路径确认）
from util.metrics import inverse_standardize_by_row

# -------------------------- 【全局可配置项】- 按需修改 --------------------------
# 全局种子列表（你的全局变量，直接修改数量/值即可）
SEED_LIST = [42, 123, 456, 789, 999]
# matplotlib绘图全局配置（解决中文乱码/负号问题，无需修改）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.dpi'] = 100
# 结果保存子目录（所有模型/图片/汇总文件都放这里，自动创建）
RESULT_SUB_DIR = "retrain_results"


# -------------------------- 【工具函数】- 复用你原版的seed固定函数，无修改 --------------------------
def set_global_seed(seed):
    """
    固定所有随机源的seed，保证训练可复现
    入参：seed由main.py指定，透传至所有训练环节
    """
    # Python原生随机（适配random搜索的随机采样）
    random.seed(seed)
    # Numpy随机（适配数据打乱、numpy相关随机操作）
    np.random.seed(seed)
    # PyTorch CPU随机（模型权重初始化、CPU上的随机操作）
    torch.manual_seed(seed)
    # PyTorch GPU随机（单卡/多卡，兼容无GPU场景）
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # 关闭CUDA随机优化，强制确定性算法（保证复现，轻微牺牲速度）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-3) -> Tuple[float, float, float]:
    """计算回归指标：MAE、MSE、MAPE（处理除零问题，与你的需求一致）"""
    # 确保输入是numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # 计算MAE
    mae = np.mean(np.abs(y_true - y_pred))
    # 计算MSE
    mse = np.mean((y_true - y_pred) ** 2)
    # 计算MAPE（加epsilon避免分母为0，*100转百分比，可根据需求注释）
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    return mae, mse, mape


# -------------------------- 【参数提取函数】- 封装原提取逻辑，返回结构化参数 --------------------------
def load_best_params(save_dir: str) -> Dict:
    """
    从final_summary.json加载并提取最优参数，做合法性校验
    Args:
        save_dir: final_summary.json所在的目录（你的超参搜索结果目录）
    Returns:
        dict: 包含所有核心参数的结构化字典，供训练函数使用
    Raises:
        FileNotFoundError: 文件不存在时抛出
        ValueError: 最优实验失败/参数缺失时抛出
    """
    # 1. 加载文件
    final_summary_path = os.path.join(save_dir, "final_summary.json")
    if not os.path.exists(final_summary_path):
        raise FileNotFoundError(f"未找到超参汇总文件：{final_summary_path}")

    with open(final_summary_path, 'r', encoding='utf-8') as f:
        final_summary = json.load(f)

    # 2. 逐层提取参数
    basic_info = final_summary.get('basic_info', {})
    best_result = final_summary.get('best_result', {})
    best_config = best_result.get('config', {})

    # 3. 核心参数提取
    extract_params = {
        # 模型结构参数（p/L/in_head）
        'p': basic_info.get('p'),
        'L': basic_info.get('L'),
        'in_head': basic_info.get('in_head'),
        # 超参搜索最优配置（核心，传入训练函数）
        'best_config': best_config,
        # 实验信息+校验项
        'origin_seed': basic_info.get('seed', 42),
        'origin_device': basic_info.get('device', 'cpu'),
        'search_mode': basic_info.get('search_mode'),
        'best_score': best_result.get('score'),
        'best_status': best_result.get('status'),
        'total_trials': basic_info.get('total_trials', 0)
    }

    # 4. 合法性校验（关键：避免用失败的配置训练）
    if not extract_params['best_config']:
        raise ValueError("提取的最优超参配置为空，检查final_summary.json格式！")
    for k in ['p', 'L', 'in_head']:
        if extract_params[k] is None:
            raise ValueError(f"模型结构参数{k}缺失，检查final_summary.json的basic_info！")

    # 5. 打印提取结果（方便调试）
    print("=" * 60)
    print("✅ 成功提取最优参数，信息如下：")
    print(f"📌 超参搜索模式：{extract_params['search_mode']} | 总试验数：{extract_params['total_trials']}")
    print(f"📌 模型结构参数：p={extract_params['p']}, L={extract_params['L']}, in_head={extract_params['in_head']}")
    print(f"📌 原训练种子：{extract_params['origin_seed']} | 原训练设备：{extract_params['origin_device']}")
    print(f"📌 最优超参配置：{extract_params['best_config']}")
    print("=" * 60 + "\n")

    return extract_params


# -------------------------- 【核心训练函数】- 重命名为evaluation_train，新增反标准化逻辑 --------------------------
def evaluation_train(
        config_dict: Dict,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        scaler: object,  # 🔴 新增：传入数据标准化的scaler实例
        device: torch.device,
        save_dir: str,
        epochs: int = 100,
        patience: int = 10,
        trial_id: int = 0,
        seed: int = 42
) -> Dict:
    """
    单seed训练函数（重命名为evaluation_train，避免与超参调优函数冲突）
    功能：三集分离+早停+损失绘图+测试集MAE/MSE/MAPE评估（反标准化后计算原始尺度指标）
    注：需提前导入你的 Configs 和 Model 类
    """
    # 固定种子+创建结果保存目录（调用你原版的seed固定函数）
    set_global_seed(seed)
    save_dir = os.path.join(save_dir, RESULT_SUB_DIR)
    os.makedirs(save_dir, exist_ok=True)

    # 1. 初始化模型（从config_dict提取p/L/in_head，适配你的模型）
    # 【适配点】保留你原有的模型导入路径
    from models.CrosstimeFormer import Model
    from util.Ctraining import Configs
    model_configs = Configs(
        p=config_dict['seq_len'],
        L=config_dict['pred_len'],
        in_head=config_dict['in_head'],
        config_dict=config_dict
    )
    model = Model(model_configs).to(device)

    # 2. 定义优化器和损失函数（与超参调优逻辑一致）
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config_dict.get('learning_rate', 1e-4),
        weight_decay=config_dict.get('weight_decay', 1e-5)
    )

    # 3. 训练参数初始化
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []
    # 文件名带seed/trial_id，避免多seed训练文件覆盖
    model_save_path = os.path.join(save_dir, f"best_model_t{trial_id}_s{seed}.pth")
    loss_plot_path = os.path.join(save_dir, f"loss_curve_t{trial_id}_s{seed}.png")

    # 4. 核心训练循环（保留早停机制，仅用训练集/验证集训练）
    for epoch in range(epochs):
        # 训练阶段：更新模型参数
        model.train()
        train_loss = 0.0
        for batch_data in train_loader:
            x_endog, x_mark_endog, x_exog, x_mark_exog, y = [d.to(device) for d in batch_data]
            optimizer.zero_grad()
            outputs = model(x_endog, x_mark_endog, x_exog, x_mark_exog)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        # 计算平均训练损失
        train_loss = train_loss / len(train_loader)
        train_losses.append(train_loss)

        # 验证阶段：无梯度计算，仅评估不更新
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_data in val_loader:
                x_endog, x_mark_endog, x_exog, x_mark_exog, y = [d.to(device) for d in batch_data]
                outputs = model(x_endog, x_mark_endog, x_exog, x_mark_exog)
                val_loss += criterion(outputs, y).item()
        # 计算平均验证损失
        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)

        # 保存最佳模型（基于验证集损失，早停核心）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch + 1, 'seed': seed, 'trial_id': trial_id,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config_dict, 'best_val_loss': best_val_loss,
                'train_losses': train_losses, 'val_losses': val_losses
            }, model_save_path)
        else:
            patience_counter += 1

        # 早停检查：达到耐心值则终止训练
        if patience_counter >= patience:
            print(f"📌 Seed {seed} | 早停于Epoch {epoch + 1} | 最佳验证损失：{best_val_loss:.6f}")
            break

        # 每10轮打印训练进度，方便监控
        if (epoch + 1) % 10 == 0:
            print(
                f"📌 Seed {seed} | Epoch {epoch + 1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

    # 5. 绘制并保存训练/验证损失曲线
    plt.clf()  # 清空画布，避免多seed绘图重叠
    plt.plot(train_losses, label='训练集损失', color='blue', linewidth=1.5)
    plt.plot(val_losses, label='验证集损失', color='red', linewidth=1.5)
    plt.xlabel('训练轮数 (Epoch)')
    plt.ylabel('损失值 (MSE，标准化后)')  # 🔴 标注损失是标准化后的值
    plt.title(f'Trial {trial_id} | Seed {seed} 训练/验证损失曲线')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()  # 自适应布局，避免标签截断
    plt.savefig(loss_plot_path)
    print(f"📊 Seed {seed} | 损失曲线已保存：{loss_plot_path}")

    # 6. 加载最佳模型，评估测试集（仅最终评估，全程不参与训练/早停）
    model.load_state_dict(torch.load(model_save_path, map_location=device)['model_state_dict'])
    model.eval()
    test_y_true_scaled, test_y_pred_scaled = [], []  # 🔴 重命名为scaled，明确是标准化后的值
    with torch.no_grad():
        for batch_data in test_loader:
            x_endog, x_mark_endog, x_exog, x_mark_exog, y = [d.to(device) for d in batch_data]
            outputs = model(x_endog, x_mark_endog, x_exog, x_mark_exog)
            # 张量转CPU+Numpy，收集所有批次结果（标准化后）
            test_y_true_scaled.append(y.cpu().numpy())
            test_y_pred_scaled.append(outputs.cpu().numpy())
    # 拼接所有批次，展平维度（适配指标计算）
    test_y_true_scaled = np.concatenate(test_y_true_scaled, axis=0).flatten()
    test_y_pred_scaled = np.concatenate(test_y_pred_scaled, axis=0).flatten()

    # 🔴 核心新增：反标准化恢复原始尺度
    test_y_true_original = inverse_standardize_by_row(test_y_true_scaled, scaler)
    test_y_pred_original = inverse_standardize_by_row(test_y_pred_scaled, scaler)

    # 🔴 计算两个版本的指标：标准化后（参考） + 原始尺度（核心）
    # 标准化后指标（仅训练参考，无实际业务意义）
    test_mae_scaled, test_mse_scaled, test_mape_scaled = calculate_metrics(test_y_true_scaled, test_y_pred_scaled)
    # 原始尺度指标（顶刊要求，有实际业务意义）
    test_mae_original, test_mse_original, test_mape_original = calculate_metrics(test_y_true_original, test_y_pred_original)

    # 🔴 打印指标（突出原始尺度，标准化仅参考）
    print(f"📈 Seed {seed} | 测试集指标（标准化后）| MAE: {test_mae_scaled:.6f} | MSE: {test_mse_scaled:.6f} | MAPE: {test_mape_scaled:.6f}%")
    print(f"📈 Seed {seed} | 测试集指标（原始尺度）| MAE: {test_mae_original:.6f} | MSE: {test_mse_original:.6f} | MAPE: {test_mape_original:.6f}%\n")

    # 7. 返回单seed训练+测试完整结果（新增原始尺度指标）
    return {
        'seed': seed, 'trial_id': trial_id, 'epochs_completed': epoch + 1,
        'best_val_loss': best_val_loss, 'final_train_loss': train_loss, 'final_val_loss': val_loss,
        # 🔴 原始尺度指标（核心，顶刊报告用）
        'test_mae_original': test_mae_original,
        'test_mse_original': test_mse_original,
        'test_mape_original': test_mape_original,
        # 🔴 标准化后指标（仅参考）
        'test_mae_scaled': test_mae_scaled,
        'test_mse_scaled': test_mse_scaled,
        'test_mape_scaled': test_mape_scaled,
        # 损失和路径信息
        'train_losses': train_losses, 'val_losses': val_losses,
        'best_model_path': model_save_path, 'loss_curve_path': loss_plot_path,
        # 🔴 保存原始/标准化的真实值/预测值（方便后续分析）
        'test_y_true_original': test_y_true_original.tolist(),
        'test_y_pred_original': test_y_pred_original.tolist(),
        'test_y_true_scaled': test_y_true_scaled.tolist(),
        'test_y_pred_scaled': test_y_pred_scaled.tolist()
    }


# -------------------------- 【顶层调用函数】- 主程序唯一需要调用的函数，新增scaler参数 --------------------------
def evaluate_best_model(
        save_dir: str,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        scaler: object,  # 🔴 新增：传入数据标准化的scaler实例
        epochs: int = 100,
        patience: int = 10,
        trial_id: int = 0
) -> Dict:
    """
    顶层一站式函数：加载最优参数 → 遍历SEED_LIST重训练 → 多seed结果汇总 → 保存所有文件
    Args:
        save_dir: final_summary.json所在的超参搜索结果目录
        train_loader/val_loader/test_loader: 三集数据加载器（主程序准备）
        scaler: 数据标准化时使用的sklearn.StandardScaler实例（仅用训练集拟合）
        epochs: 训练轮数
        patience: 早停耐心值
        trial_id: 试验ID（单配置训练设为0即可）
    Returns:
        dict: 多seed训练的完整汇总结果（含原始尺度指标的均值/标准差）
    """
    # 1. 提取并校验最优参数
    extract_params = load_best_params(save_dir)
    best_config = extract_params['best_config']
    # 2. 确定训练设备（优先复用原训练设备，无则自动检测）
    device = torch.device(extract_params['origin_device'] if torch.cuda.is_available() else 'cpu')
    print(f"⚙️  训练设备已确定：{device}\n")

    # 3. 遍历全局SEED_LIST，逐种子调用evaluation_train训练
    all_seed_results = []
    for seed in SEED_LIST:
        seed_train_result = evaluation_train(
            config_dict=best_config,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            scaler=scaler,  # 🔴 传递scaler到训练函数
            device=device,
            save_dir=save_dir,
            epochs=epochs,
            patience=patience,
            trial_id=trial_id,
            seed=seed
        )
        all_seed_results.append(seed_train_result)

    # 4. 多seed结果汇总（核心统计原始尺度指标）
    # 🔴 原始尺度指标汇总（顶刊报告用）
    seed_maes_original = [res['test_mae_original'] for res in all_seed_results]
    seed_mses_original = [res['test_mse_original'] for res in all_seed_results]
    seed_mapes_original = [res['test_mape_original'] for res in all_seed_results]
    # 🔴 标准化后指标汇总（仅参考）
    seed_maes_scaled = [res['test_mae_scaled'] for res in all_seed_results]
    seed_mses_scaled = [res['test_mse_scaled'] for res in all_seed_results]
    seed_mapes_scaled = [res['test_mape_scaled'] for res in all_seed_results]
    # 验证损失汇总
    seed_best_val_losses = [res['best_val_loss'] for res in all_seed_results]

    # 构建汇总结果字典
    final_summary_result = {
        # 基础配置信息
        'save_dir': save_dir, 'trial_id': trial_id, 'seed_list': SEED_LIST,
        'train_epochs': epochs, 'early_stop_patience': patience, 'train_device': str(device),
        # 最优参数信息
        'best_config': best_config, 'extract_params': extract_params,
        # 所有seed的详细训练/测试结果
        'all_seed_detailed_results': all_seed_results,
        # 🔴 核心：原始尺度指标统计（顶刊规范）
        'test_mae_original_mean': float(np.mean(seed_maes_original)), 'test_mae_original_std': float(np.std(seed_maes_original)),
        'test_mse_original_mean': float(np.mean(seed_mses_original)), 'test_mse_original_std': float(np.std(seed_mses_original)),
        'test_mape_original_mean': float(np.mean(seed_mapes_original)), 'test_mape_original_std': float(np.std(seed_mapes_original)),
        # 🔴 参考：标准化后指标统计
        'test_mae_scaled_mean': float(np.mean(seed_maes_scaled)), 'test_mae_scaled_std': float(np.std(seed_maes_scaled)),
        'test_mse_scaled_mean': float(np.mean(seed_mses_scaled)), 'test_mse_scaled_std': float(np.std(seed_mses_scaled)),
        'test_mape_scaled_mean': float(np.mean(seed_mapes_scaled)), 'test_mape_scaled_std': float(np.std(seed_mapes_scaled)),
        # 验证损失
        'best_val_loss_mean': float(np.mean(seed_best_val_losses)),
        'best_val_loss_std': float(np.std(seed_best_val_losses))
    }

    # 5. 保存多seed汇总结果到JSON文件（方便后续分析/复现）
    summary_save_path = os.path.join(save_dir, RESULT_SUB_DIR, f"multi_seed_evaluation_summary_t{trial_id}.json")
    with open(summary_save_path, 'w', encoding='utf-8') as f:
        json.dump(final_summary_result, f, ensure_ascii=False, indent=4)

    # 6. 打印最终汇总结果（突出原始尺度指标）
    print("=" * 80)
    print("🎉 多Seed最优参数重训练评估全部完成！最终汇总结果（原始尺度）：")
    print(f"📌 种子列表：{SEED_LIST} | 训练种子数量：{len(SEED_LIST)}")
    print(f"📌 测试集MAE：{final_summary_result['test_mae_original_mean']:.6f} ± {final_summary_result['test_mae_original_std']:.6f}")
    print(f"📌 测试集MSE：{final_summary_result['test_mse_original_mean']:.6f} ± {final_summary_result['test_mse_original_std']:.6f}")
    print(f"📌 测试集MAPE：{final_summary_result['test_mape_original_mean']:.6f}% ± {final_summary_result['test_mape_original_std']:.6f}%")
    print(
        f"📌 最佳验证损失均值：{final_summary_result['best_val_loss_mean']:.6f} ± {final_summary_result['best_val_loss_std']:.6f}")
    print(f"📁 所有结果文件保存至：{os.path.join(save_dir, RESULT_SUB_DIR)}")
    print(f"📄 多seed汇总文件路径：{summary_save_path}")
    print("=" * 80)

    return final_summary_result

# -------------------------- 【主程序调用示例】- 注释掉，供参考使用（新增scaler传递） --------------------------
if __name__ == "__main__":
     # 1. 数据预处理：加载数据+拟合scaler（仅用训练集，避免数据泄露）
     from sklearn.preprocessing import StandardScaler
     from util.data_process import standardize_by_row
     from torch.utils.data import DataLoader
     import pandas as pd
     from util.data_process import (
         standardize_by_row, apply_scaler, roll_split_exogen, roll_split_endogen,
         roll_split_y, roll_split_exo_to_lag_p, build_ts_dataloaders  # 新增build_ts_dataloaders
     )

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
     file_name = 'D:/大学生活/RA-机器学习/CrosstimeFormer/Dataset/all_datasets/all_datasets/exchange_rate/exchange_rate.csv'
     df = pd.read_csv(file_name)

     # 核心预测行业
     industry_endogen = '3'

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
     total_endo_cols = df_endogen.shape[1]
     split_index_endo = int(total_endo_cols * train_size)
     df_endogen_train = df_endogen.iloc[:, :split_index_endo]

     _, exo_scaler = standardize_by_row(df_exogen_train)
     _, endo_scaler = standardize_by_row(df_endogen_train)
     exo_scaled = apply_scaler(df_exogen, exo_scaler).T
     endo_scaled = apply_scaler(df_endogen, endo_scaler).T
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

     save_dir = "D:/大学生活/RA-机器学习/CrosstimeFormer/hyperparameter_results_20260204_112628"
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
         save_dir="D:/大学生活/RA-机器学习/CrosstimeFormer/hyperparameter_results_20260204_112628",
         train_loader=train_loader,
         val_loader=val_loader,
         test_loader=test_loader,
         scaler=endo_scaler,  # 🔴 必须传入拟合好的scaler
         epochs=100,
         patience=10
     )