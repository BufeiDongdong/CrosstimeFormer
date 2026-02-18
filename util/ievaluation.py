# iTransformer专属评估文件 - evaluation.py
# 适配iTransformer内置标准化/反标准化，删除外部反标准化逻辑
# 功能：加载超参调优结果+多Seed重训练+三集评估+损失绘图+标准化尺度指标计算
# 调用方式：主程序导入evaluate_best_model，传入超参保存目录+三集DataLoader即可

import json
import os
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

# -------------------------- 【全局可配置项】- 按需修改 --------------------------
# 多Seed重训练列表（顶刊常用5个种子，保证结果鲁棒性）
SEED_LIST = [42, 123, 456, 789, 999]
# matplotlib绘图配置（解决中文乱码/负号/分辨率问题）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.dpi'] = 100
# 重训练结果保存子目录（自动创建，存放模型/损失图/汇总文件）
RESULT_SUB_DIR = "retrain_results"

# -------------------------- 【工具函数】- 复用超参调优的seed固定逻辑 --------------------------
def set_global_seed(seed):
    """固定所有随机源，保证iTransformer训练可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-3) -> Tuple[float, float, float]:
    """计算回归核心指标：MAE、MSE、MAPE（处理除零问题）"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mse = float(np.mean((y_true - y_pred) ** 2))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100)  # 转百分比
    return mae, mse, mape

# -------------------------- 【参数提取函数】- 适配iTransformer参数 --------------------------
def load_best_params(save_dir: str) -> Dict:
    """从超参调优的final_summary.json提取iTransformer最优参数，做合法性校验"""
    final_summary_path = os.path.join(save_dir, "final_summary.json")
    if not os.path.exists(final_summary_path):
        raise FileNotFoundError(f"未找到超参汇总文件：{final_summary_path}")

    with open(final_summary_path, 'r', encoding='utf-8') as f:
        final_summary = json.load(f)

    # 逐层提取iTransformer相关参数
    basic_info = final_summary.get('basic_info', {})
    best_result = final_summary.get('best_result', {})
    best_config = best_result.get('config', {})

    # 提取iTransformer核心参数
    extract_params = {
        # iTransformer核心结构参数
        'seq_len': basic_info.get('seq_len'),  # 30，输入序列长
        'pred_len': basic_info.get('pred_len'),# 10，预测序列长
        'c_in': basic_info.get('c_in'),        # 8，特征数/行业数
        # 超参搜索最优配置
        'best_config': best_config,
        # 实验基础信息
        'origin_seed': basic_info.get('seed', 42),
        'origin_device': basic_info.get('device', 'cpu'),
        'search_mode': basic_info.get('search_mode'),
        'best_val_loss': best_result.get('best_val_loss'),
        'total_trials': basic_info.get('total_trials', 0)
    }

    # 合法性校验
    if not extract_params['best_config']:
        raise ValueError("提取的最优超参配置为空，检查final_summary.json格式！")
    for k in ['seq_len', 'pred_len', 'c_in']:
        if extract_params[k] is None:
            raise ValueError(f"iTransformer结构参数{k}缺失，检查final_summary.json的basic_info！")

    # 打印提取结果
    print("=" * 60)
    print("✅ 成功提取iTransformer最优参数，信息如下：")
    print(f"📌 超参搜索模式：{extract_params['search_mode']} | 总试验数：{extract_params['total_trials']}")
    print(f"📌 iTransformer结构参数：seq_len={extract_params['seq_len']}, pred_len={extract_params['pred_len']}, c_in={extract_params['c_in']}")
    print(f"📌 原训练种子：{extract_params['origin_seed']} | 原训练设备：{extract_params['origin_device']}")
    print(f"📌 超参搜索最优验证损失：{extract_params['best_val_loss']:.6f}")
    print(f"📌 最优超参配置：{extract_params['best_config']}")
    print("=" * 60 + "\n")

    return extract_params



def evaluation_train(
        config_dict: Dict,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        device: torch.device,
        save_dir: str,
        target_col_idx: int,  # 新增：核心行业列索引
        industry_endogen:str,
        epochs: int = 100,
        patience: int = 10,
        trial_id: int = 0,
        seed: int = 42
) -> Dict:
    """
    单Seed重训练函数（核心修改：仅计算核心行业Metrics）
    :param target_col_idx: 核心预测行业对应的列索引
    """
    # 固定种子+创建结果保存目录
    set_global_seed(seed)
    RESULT_SUB_DIR = "retrain_results"
    save_dir = os.path.join(save_dir, RESULT_SUB_DIR)
    os.makedirs(save_dir, exist_ok=True)

    # 初始化iTransformer模型
    from models.iTransformer import Model
    from util.itraining import Configs
    model_configs = Configs(
        seq_len=config_dict.get('seq_len', 30),
        pred_len=config_dict.get('pred_len',10),
        c_in=config_dict.get('c_in'),
        config_dict=config_dict
    )
    model = Model(model_configs).to(device)

    # 优化器+损失函数
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config_dict.get('learning_rate', 1e-4),
        weight_decay=config_dict.get('weight_decay', 1e-5)
    )

    # 训练参数初始化
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []
    model_save_path = os.path.join(save_dir, f"iTransformer_best_model_t{trial_id}_s{seed}.pth")
    loss_plot_path = os.path.join(save_dir, f"loss_curve_t{trial_id}_s{seed}.png")

    # 核心训练循环
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            # 构造iTransformer前向4个参数
            B, L, C = x.shape
            x_mark_enc = torch.zeros(B, L, 0).to(device)
            x_dec = torch.zeros(B, model_configs.pred_len, C).to(device)
            x_mark_dec = torch.zeros(B, model_configs.pred_len, 0).to(device)

            # 前向传播
            outputs = model(x, x_mark_enc, x_dec, x_mark_dec)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss = train_loss / len(train_loader)
        train_losses.append(train_loss)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                # 构造iTransformer前向4个参数
                B, L, C = x.shape
                x_mark_enc = torch.zeros(B, L, 0).to(device)
                x_dec = torch.zeros(B, model_configs.pred_len, C).to(device)
                x_mark_dec = torch.zeros(B, model_configs.pred_len, 0).to(device)
                # 前向传播
                outputs = model(x, x_mark_enc, x_dec, x_mark_dec)
                val_loss += criterion(outputs, y).item()
        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)

        # 保存最佳模型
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

        # 早停检查
        if patience_counter >= patience:
            print(f"📌 Seed {seed} | 早停于Epoch {epoch + 1} | 最佳验证损失：{best_val_loss:.6f}")
            break

        # 每10轮打印进度
        if (epoch + 1) % 10 == 0:
            print(
                f"📌 Seed {seed} | Epoch {epoch + 1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

    # 绘制并保存损失曲线
    plt.clf()
    plt.plot(train_losses, label='训练集损失', color='blue', linewidth=1.5)
    plt.plot(val_losses, label='验证集损失', color='red', linewidth=1.5)
    plt.xlabel('训练轮数 (Epoch)')
    plt.ylabel('损失值 (MSE，标准化后)')
    plt.title(f'iTransformer | Trial {trial_id} | Seed {seed} 训练/验证损失曲线')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(loss_plot_path)
    print(f"📊 Seed {seed} | 损失曲线已保存：{loss_plot_path}")

    # 加载最佳模型，评估测试集（核心修改：仅提取核心行业数据）
    model.load_state_dict(torch.load(model_save_path, map_location=device)['model_state_dict'])
    model.eval()
    test_y_true, test_y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            # 构造iTransformer前向4个参数
            B, L, C = x.shape
            x_mark_enc = torch.zeros(B, L, 0).to(device)
            x_dec = torch.zeros(B, model_configs.pred_len, C).to(device)
            x_mark_dec = torch.zeros(B, model_configs.pred_len, 0).to(device)
            # 前向传播预测
            outputs = model(x, x_mark_enc, x_dec, x_mark_dec)

            # 核心修改：仅提取核心行业数据
            y_core = y[:, :, target_col_idx]  # 核心行业真实值
            outputs_core = outputs[:, :, target_col_idx]  # 核心行业预测值

            # 收集核心行业结果
            test_y_true.append(y_core.cpu().numpy())
            test_y_pred.append(outputs_core.cpu().numpy())

    # 拼接所有批次结果
    test_y_true = np.concatenate(test_y_true, axis=0).flatten()
    test_y_pred = np.concatenate(test_y_pred, axis=0).flatten()

    # 计算核心行业标准化尺度指标
    test_mae, test_mse, test_mape = calculate_metrics(test_y_true, test_y_pred)

    # 打印核心行业指标
    print(
        f"📈 Seed {seed} | 核心行业({industry_endogen})测试集指标 | MAE: {test_mae:.6f} | MSE: {test_mse:.6f} | MAPE: {test_mape:.2f}%\n")

    # 返回单Seed完整结果（核心修改：仅保留核心行业Metrics）
    return {
        'seed': seed, 'trial_id': trial_id, 'epochs_completed': epoch + 1,
        'best_val_loss': best_val_loss, 'final_train_loss': train_loss, 'final_val_loss': val_loss,
        # 核心行业信息
        'core_industry': industry_endogen,
        # 核心行业Metrics
        'core_test_mae': test_mae,
        'core_test_mse': test_mse,
        'core_test_mape': test_mape,
        # 损失和文件路径
        'train_losses': train_losses, 'val_losses': val_losses,
        'best_model_path': model_save_path, 'loss_curve_path': loss_plot_path,
        # 核心行业真实值/预测值
        'core_test_y_true': test_y_true.tolist(),
        'core_test_y_pred': test_y_pred.tolist()
    }

# -------------------------- 【顶层调用函数】- 移除scaler参数 --------------------------
def evaluate_best_model(
        save_dir: str,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        target_col_idx: int,  # 新增：核心行业列索引
        industry_endogen:str,
        epochs: int = 100,
        patience: int = 10,
        trial_id: int = 0
) -> Dict:
    """
    顶层一站式函数（核心修改：仅汇总核心行业Metrics）
    :param target_col_idx: 核心预测行业对应的列索引
    """
    # 提取并校验iTransformer最优参数
    extract_params = load_best_params(save_dir)
    best_config = extract_params['best_config']
    # 确定训练设备
    device = torch.device(extract_params['origin_device'] if torch.cuda.is_available() else 'cpu')
    print(f"⚙️  iTransformer训练设备已确定：{device}\n")

    # 多Seed列表
    SEED_LIST = [42, 123, 456, 789, 999]

    # 遍历多Seed重训练
    all_seed_results = []
    for seed in SEED_LIST:
        seed_train_result = evaluation_train(
            config_dict=best_config,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            save_dir=save_dir,
            target_col_idx=target_col_idx,  # 传递核心行业索引
            industry_endogen=industry_endogen,
            epochs=epochs,
            patience=patience,
            trial_id=trial_id,
            seed=seed
        )
        all_seed_results.append(seed_train_result)

    # 多Seed核心行业Metrics汇总
    seed_maes = [res['core_test_mae'] for res in all_seed_results]
    seed_mses = [res['core_test_mse'] for res in all_seed_results]
    seed_mapes = [res['core_test_mape'] for res in all_seed_results]
    seed_best_val_losses = [res['best_val_loss'] for res in all_seed_results]

    # 构建最终汇总字典（核心修改：聚焦核心行业）
    final_summary_result = {
        # 基础配置
        'save_dir': save_dir, 'trial_id': trial_id, 'seed_list': SEED_LIST,
        'train_epochs': epochs, 'early_stop_patience': patience, 'train_device': str(device),
        # 核心行业信息
        'core_industry': industry_endogen,
        'core_industry_col_idx': target_col_idx,
        # iTransformer最优参数
        'best_config': best_config, 'extract_params': extract_params,
        # 所有Seed的详细结果
        'all_seed_detailed_results': all_seed_results,
        # 核心行业Metrics统计（均值±标准差）
        'core_test_mae_mean': float(np.mean(seed_maes)),
        'core_test_mae_std': float(np.std(seed_maes)),
        'core_test_mse_mean': float(np.mean(seed_mses)),
        'core_test_mse_std': float(np.std(seed_mses)),
        'core_test_mape_mean': float(np.mean(seed_mapes)),
        'core_test_mape_std': float(np.std(seed_mapes)),
        # 验证损失统计
        'best_val_loss_mean': float(np.mean(seed_best_val_losses)),
        'best_val_loss_std': float(np.std(seed_best_val_losses))
    }

    # 保存多Seed汇总结果（核心修改：文件名包含核心行业）
    RESULT_SUB_DIR = "retrain_results"
    summary_save_path = os.path.join(save_dir, RESULT_SUB_DIR,
                                     f"iTransformer_core_industry_{industry_endogen}_summary_t{trial_id}.json")
    with open(summary_save_path, 'w', encoding='utf-8') as f:
        json.dump(final_summary_result, f, ensure_ascii=False, indent=4)

    # 打印最终核心行业汇总结果
    print("=" * 80)
    print(f"🎉 iTransformer 多Seed重训练完成 | 核心预测行业：{industry_endogen}")
    print(f"📌 种子列表：{SEED_LIST} | 训练种子数量：{len(SEED_LIST)}")
    print(
        f"📌 核心行业测试集MAE：{final_summary_result['core_test_mae_mean']:.6f} ± {final_summary_result['core_test_mae_std']:.6f}")
    print(
        f"📌 核心行业测试集MSE：{final_summary_result['core_test_mse_mean']:.6f} ± {final_summary_result['core_test_mse_std']:.6f}")
    print(
        f"📌 核心行业测试集MAPE：{final_summary_result['core_test_mape_mean']:.2f}% ± {final_summary_result['core_test_mape_std']:.2f}%")
    print(
        f"📌 最佳验证损失均值：{final_summary_result['best_val_loss_mean']:.6f} ± {final_summary_result['best_val_loss_std']:.6f}")
    print(f"📁 所有结果文件保存至：{os.path.join(save_dir, RESULT_SUB_DIR)}")
    print(f"📄 核心行业汇总文件路径：{summary_save_path}")
    print("=" * 80)

    return final_summary_result

