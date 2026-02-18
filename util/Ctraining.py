# ===================== 基础库导入（新增训练/调优所需依赖） =====================
import itertools
import random
import numpy as np
# 训练/模型核心
import torch
import torch.nn as nn
# 超参数调优所需：文件操作/序列化/时间戳
import os
import json
from datetime import datetime

# ===================== 自定义模块导入（训练/调优依赖） =====================
# 纯模型类（模型结构）
from models.CrosstimeFormer import Model
# 数据加载函数（一站式构建DataLoader）
from util.data_process import build_ts_dataloaders


# ===================== 新增：跨库固定seed工具函数（接收外部seed，main.py传参） =====================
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


# ===================== 超参数配置类（原有，解耦p/L/in_head） =====================
class HyperparameterConfig:
    """
    超参数配置类：定义调优搜索空间，生成网格/随机配置组合
    入参：p/L/in_head为必传，解耦外部全局变量
    """

    def __init__(self, p, L, in_head, search_mode='grid'):
        self.p = p
        self.L = L
        self.in_head = in_head
        self.search_mode = search_mode

        # 基础序列参数（从入参初始化）
        self.seq_len = self.p
        self.pred_len = self.L
        self.c_in_endog = self.p
        self.c_in_exog = self.p

        # 定义搜索空间
        self.define_search_space()

    def define_search_space(self):
        if self.search_mode == 'grid':
            self.search_space = {
                'd_model': [64, 128, 256, 512],
                'n_heads': [4, 8, 16],
                'e_layers': [2, 4, 6],
                'd_ff': [1024, 2048, 4096],
                'dropout': [0.1, 0.2, 0.3],
                'learning_rate': [1e-4, 5e-4, 1e-3],
                'weight_decay': [1e-5, 1e-4, 1e-3],
                'batch_size': [32, 64],
            }
        elif self.search_mode == 'random':
            self.search_space = {
                'd_model': {'type': 'choice', 'values': [64, 128, 256, 512]},
                'n_heads': {'type': 'choice', 'values': [4, 8, 16, 32]},
                'e_layers': {'type': 'choice', 'values': [1, 2, 4, 6, 8]},
                'd_ff': {'type': 'choice', 'values': [512, 1024, 2048, 4096]},
                'dropout': {'type': 'uniform', 'min': 0.1, 'max': 0.5},
                'learning_rate': {'type': 'loguniform', 'min': 1e-5, 'max': 1e-2},
                'weight_decay': {'type': 'loguniform', 'min': 1e-6, 'max': 1e-2},
                'batch_size': {'type': 'choice', 'values': [8, 16, 32, 64]},
            }

    def generate_grid_configs(self):
        """生成网格搜索所有配置组合"""
        keys = list(self.search_space.keys())
        values = list(self.search_space.values())
        all_combinations = list(itertools.product(*values))

        configs = []
        for combo in all_combinations:
            config = dict(zip(keys, combo))
            # 补充固定基础参数
            config.update({
                'seq_len': self.seq_len,
                'pred_len': self.pred_len,
                'c_in_endog': self.c_in_endog,
                'c_in_exog': self.c_in_exog,
                'in_head': self.in_head,
                'activation': 'gelu',
                'output_attention': False,
                'factor': 5,
                'use_norm': True,
                'class_strategy': 'projection',
            })
            configs.append(config)
        return configs

    def generate_random_configs(self, n_trials=30):
        """生成随机搜索配置"""
        configs = []
        for _ in range(n_trials):
            config = {}
            for key, dist in self.search_space.items():
                if dist['type'] == 'choice':
                    config[key] = random.choice(dist['values'])
                elif dist['type'] == 'uniform':
                    config[key] = random.uniform(dist['min'], dist['max'])
                elif dist['type'] == 'loguniform':
                    min_val = np.log10(dist['min'])
                    max_val = np.log10(dist['max'])
                    config[key] = 10 ** random.uniform(min_val, max_val)
            # 补充固定基础参数
            config.update({
                'seq_len': self.seq_len,
                'pred_len': self.pred_len,
                'c_in_endog': self.c_in_endog,
                'c_in_exog': self.c_in_exog,
                'in_head': self.in_head,
                'activation': 'gelu',
                'output_attention': False,
                'factor': 5,
                'use_norm': True,
                'class_strategy': 'projection',
            })
            configs.append(config)
        return configs


# ===================== 模型基础配置类（原有，解耦p/L/in_head） =====================
class Configs:
    """
    模型基础配置类：给Model传参，支持默认配置/超参数搜索字典初始化
    入参：p/L/in_head为必传，config_dict为可选（搜索用）
    """

    def __init__(self, p, L, in_head, config_dict=None):
        self.p = p
        self.L = L
        self.in_head = in_head

        if config_dict:
            # 超参数搜索模式：从字典加载所有参数（优先级更高）
            for key, value in config_dict.items():
                setattr(self, key, value)
        else:
            # 默认配置模式：从入参初始化基础参数
            self.seq_len = self.p
            self.pred_len = self.L
            self.c_in_endog = self.p
            self.c_in_exog = self.p
            self.d_model = 128
            self.n_heads = 8
            self.in_head = self.in_head
            self.e_layers = 4
            self.d_ff = 2048
            self.dropout = 0.1
            self.activation = 'gelu'
            self.output_attention = False
            self.factor = 5
            self.use_norm = True
            self.class_strategy = 'projection'


# ===================== 新增：带早停的模型训练函数（适配重构后Configs） =====================
def train_model_with_config(config_dict, train_loader, val_loader, device,
                            epochs=100, patience=10, trial_id=0, save_dir=".", seed=42):  # --- 修改：增加seed入参，默认42 ---
    """
    使用特定配置训练模型（适配重构后Configs，新增save_dir统一保存路径）
    Args:
        config_dict: 超参数字典（包含p/L/in_head/模型/训练参数）
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 训练设备(cuda/cpu)
        epochs: 训练轮数
        patience: 早停耐心值
        trial_id: 试验ID（用于保存模型）
        save_dir: 模型/结果保存目录（由调优函数传入）
        seed: 随机种子（由main.py指定，调优函数透传）--- 新增：参数说明 ---
    Returns:
        dict: 包含训练结果的字典
    """
    # --- 新增：函数开头立即固定seed（核心！保证模型初始化/后续随机操作基于固定seed） ---
    set_global_seed(seed)

    # 1. 从config_dict提取p/L/in_head，实例化适配后的Configs（核心修复）
    configs = Configs(
        p=config_dict['seq_len'],
        L=config_dict['pred_len'],
        in_head=config_dict['in_head'],
        config_dict=config_dict
    )

    # 2. 初始化模型并迁移到设备（seed后执行，权重初始化随机序列固定）
    model = Model(configs).to(device)

    # 3. 定义损失函数和优化器（从config_dict取参数，适配调优）
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config_dict.get('learning_rate', 1e-4),
        weight_decay=config_dict.get('weight_decay', 1e-5)
    )

    # 4. 训练参数初始化
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []

    # 5. 开始训练循环
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0

        for batch_data in train_loader:
            # 批次数据设备迁移
            x_endog, x_mark_endog, x_exog, x_mark_exog, y = [d.to(device) for d in batch_data]

            optimizer.zero_grad()
            outputs = model(x_endog, x_mark_endog, x_exog, x_mark_exog)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # 平均训练损失
        train_loss = train_loss / len(train_loader)
        train_losses.append(train_loss)

        # 验证阶段（无梯度计算）
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_data in val_loader:
                x_endog, x_mark_endog, x_exog, x_mark_exog, y = [d.to(device) for d in batch_data]
                outputs = model(x_endog, x_mark_endog, x_exog, x_mark_exog)
                loss = criterion(outputs, y)
                val_loss += loss.item()

        # 平均验证损失
        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)

        # 保存最佳模型（路径指向save_dir，核心修改）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # 模型保存路径：save_dir + trial_id，避免覆盖
            model_save_path = os.path.join(save_dir, f"best_model_trial_{trial_id}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config_dict,
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'seed': seed,  # --- 新增：保存seed到模型文件，方便后续复现 ---
            }, model_save_path)
        else:
            patience_counter += 1

        # 早停检查
        if patience_counter >= patience:
            print(f"  早停在 Epoch {epoch + 1}")
            break

        # 每10轮打印训练进度
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

    # 返回训练结果字典
    return {
        'trial_id': trial_id,
        'config': config_dict,
        'best_val_loss': best_val_loss,
        'final_val_loss': val_loss,
        'final_train_loss': train_loss,
        'epochs_completed': epoch + 1,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'seed': seed,  # --- 新增：返回seed到结果字典，方便汇总 ---
    }


# ===================== 新增：超参数调优主函数（统一DataLoader构建，适配重构后类） =====================
def hyperparameter_tuning(endo_array, exo_split_array, y_array, p, L, in_head,
                          search_mode='grid', n_trials=None, epochs=100, patience=10,
                          seed=42,name='exchange'):  # --- 修改：增加seed入参，默认42 ---
    """
    超参数调优主函数（适配重构后类，调用统一DataLoader构建，删除冗余代码）
    新增入参：p/L/in_head（传给HyperparameterConfig，解耦全局变量）
    新增入参：seed（随机种子，由main.py指定，透传至所有训练试验）--- 新增：参数说明 ---
    其他参数：保持原有功能
    """
    # 1. 创建时间戳命名的保存目录，避免结果覆盖
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"hyperparameter_results_{name}_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    # 2. 设备自动检测
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"✅ 超参数调优开始 | 使用设备: {DEVICE} | 结果保存目录: {save_dir} | 固定Seed: {seed}")  # --- 修改：打印seed，方便日志查看 ---
    print(f"✅ 搜索模式: {search_mode} | 预设试验数: {n_trials if n_trials else '全部'}")
    print("=" * 80)

    # 3. 初始化超参数配置类（传入p/L/in_head，核心适配）
    hp_config = HyperparameterConfig(p=p, L=L, in_head=in_head, search_mode=search_mode)

    set_global_seed(seed)

    # 4. 生成调优配置列表（网格/随机）
    if search_mode == 'grid':
        all_configs = hp_config.generate_grid_configs()
        # 限制试验数（若指定n_trials，取前n_trials个）
        if n_trials and isinstance(n_trials, int) and n_trials < len(all_configs):
            all_configs = all_configs[:n_trials]
    else:  # random
        all_configs = hp_config.generate_random_configs(n_trials=n_trials or 30)

    print(f"🔍 生成有效配置数: {len(all_configs)} | 即将开始逐组训练")
    print("=" * 80)

    # 5. 初始化结果存储
    all_results = []
    best_result = None

    # 6. 遍历所有配置，逐组训练+验证
    for trial_id, config in enumerate(all_configs):
        print(f"\n🔬 开始试验 {trial_id + 1}/{len(all_configs)} | 使用Seed: {seed}")  # --- 修改：打印当前试验seed ---
        print(f"📌 核心配置: d_model={config['d_model']}, n_heads={config['n_heads']}, e_layers={config['e_layers']}")
        print(
            f"📌 训练配置: lr={config['learning_rate']:.6f}, batch_size={config['batch_size']}, dropout={config['dropout']}")

        try:
            # 核心修改：调用统一的DataLoader构建函数，删除原有手动构建冗余代码
            train_loader, val_loader, _,_ = build_ts_dataloaders(
                endo_array=endo_array,
                exo_split_array=exo_split_array,
                y_array=y_array,
                seq_len=config['seq_len'],  # 从config取，与模型一致
                pred_len=config['pred_len'],  # 从config取，与模型一致
                batch_size=config['batch_size'],  # 从config取，调优参数
                val_ratio=0.2  # 固定验证集比例，也可加入调优
            )

            # 训练当前配置模型（传入save_dir+seed，统一保存路径+固定随机）--- 修改：透传seed参数 ---
            trial_result = train_model_with_config(
                config_dict=config,
                train_loader=train_loader,
                val_loader=val_loader,
                device=DEVICE,
                epochs=epochs,
                patience=patience,
                trial_id=trial_id,
                save_dir=save_dir,
                seed=seed  # --- 核心：将全局seed透传给单组训练函数 ---
            )

            # 存储试验结果
            all_results.append(trial_result)

            # 更新最佳结果（按验证损失排序）
            if best_result is None or trial_result['best_val_loss'] < best_result['best_val_loss']:
                best_result = trial_result
                print(f"🎉 新最佳结果！验证损失: {trial_result['best_val_loss']:.6f}（试验#{trial_id}）")

            # 保存当前试验单独结果（json格式，易查看）
            trial_result_path = os.path.join(save_dir, f"trial_{trial_id}_result.json")
            with open(trial_result_path, 'w', encoding='utf-8') as f:
                json.dump(trial_result, f, indent=2, default=str)

            # 每5个试验保存一次汇总结果，防止程序中断丢失数据
            if (trial_id + 1) % 5 == 0:
                interim_summary = {
                    'update_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'completed_trials': trial_id + 1,
                    'total_trials': len(all_configs),
                    'best_result': best_result,
                    'all_completed_results': all_results,
                    'seed': seed,  # --- 新增：保存seed到中间汇总，方便日志 ---
                }
                with open(os.path.join(save_dir, "interim_summary.json"), 'w', encoding='utf-8') as f:
                    json.dump(interim_summary, f, indent=2, default=str)

        # 捕获单组试验异常，不中断整体调优
        except Exception as e:
            error_info = f"试验#{trial_id}失败: {str(e)[:200]}（截断）"
            print(f"❌ {error_info}")
            all_results.append({
                'trial_id': trial_id,
                'status': 'failed',
                'error': error_info,
                'seed': seed  # --- 新增：失败试验也记录seed，方便排查 ---
            })
            continue

    # 7. 保存最终完整汇总结果
    final_summary = {
        'basic_info': {
            'search_mode': search_mode,
            'total_trials': len(all_configs),
            'completed_trials': len(all_results),
            'successful_trials': len([r for r in all_results if r.get('status') != 'failed']),
            'timestamp': timestamp,
            'device': str(DEVICE),
            'p': p, 'L': L, 'in_head': in_head,
            'seed': seed,  # --- 新增：全局seed写入最终汇总，核心复现信息 ---
        },
        'best_result': best_result,
        'all_trials_results': all_results
    }
    final_summary_path = os.path.join(save_dir, "final_summary.json")
    with open(final_summary_path, 'w', encoding='utf-8') as f:
        json.dump(final_summary, f, indent=2, default=str)

    # 8. 调优完成，打印结果分析
    print("\n" + "=" * 80)
    print("📊 超参数调优全部完成！结果汇总")
    print("=" * 80)
    if best_result:
        print(f"🏆 最佳试验ID: #{best_result['trial_id']}")
        print(f"🏆 最佳验证损失: {best_result['best_val_loss']:.6f}")
        print(f"🏆 训练完成轮数: {best_result['epochs_completed']}")
        print(f"🏆 训练使用Seed: {best_result['seed']}")  # --- 修改：打印seed，方便复现 ---
        print(f"🏆 最优核心配置:")
        core_params = ['d_model', 'n_heads', 'e_layers', 'd_ff', 'dropout', 'learning_rate', 'batch_size']
        for k in core_params:
            print(f"  • {k}: {best_result['config'][k]}")
    else:
        print("❌ 无成功试验，未找到最佳配置")
    print(f"\n📁 所有结果已保存至: {os.path.abspath(save_dir)}")

    return all_results, best_result, save_dir