# ===================== 基础库导入 =====================
import itertools
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
import os
import json
from datetime import datetime

# ===================== 自定义模块导入（确保iTransformer路径正确） =====================
from models.iTransformer import Model

# ===================== 核心：极简数据集类（直接加载现成的X和y） =====================
class TSXYDataset(Dataset):
    """适配现成X(7549,30,8)/y(7549,10,8)，无任何序列生成逻辑"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X) if isinstance(X, np.ndarray) else X.float()
        self.y = torch.FloatTensor(y) if isinstance(y, np.ndarray) else y.float()
        assert self.X.shape[0] == self.y.shape[0], f"X和y样本数不匹配！X:{self.X.shape[0]}, y:{self.y.shape[0]}"

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ===================== 保留：全局seed固定（保证训练可复现） =====================
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ===================== 修正：超参数配置类【补全缺失的embed/freq固定参数】 =====================
class HyperparameterConfig:
    """
    超参数搜索空间配置：网格/随机搜索
    【核心补充】：新增embed/freq固定参数，解决模型初始化报错
    """
    def __init__(self, seq_len, pred_len, c_in, search_mode='grid'):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_in = c_in  # 对应模型中x_enc.shape[2]（特征数/变量数）
        self.search_mode = search_mode
        self.define_search_space()

    def define_search_space(self):
        if self.search_mode == 'grid':
            self.search_space = {
                'd_model': [64, 128, 256],
                'n_heads': [4, 8],        # 建议整除d_model，适配8特征
                'e_layers': [2, 4],       # 层数不宜过多，防止过拟合
                'd_ff': [512, 1024, 2048],
                'dropout': [0.1, 0.2, 0.3],
                'learning_rate': [1e-4, 5e-4, 1e-3],
                'weight_decay': [1e-5, 1e-4],
                'batch_size': [32, 64]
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
        configs = []
        for combo in list(itertools.product(*self.search_space.values())):
            config = dict(zip(self.search_space.keys(), combo))
            # 【核心补充】：补全模型必传的固定参数，包括新增的embed/freq
            config.update({
                'seq_len': self.seq_len,
                'pred_len': self.pred_len,
                'c_in': self.c_in,
                'activation': 'gelu',
                'output_attention': False,
                'factor': 5,
                'use_norm': True,
                'class_strategy': 'projection',
                'embed': 'fixed',  # 【缺失补全】嵌入类型，无时间标记时设为fixed/learnable均可
                'freq': 'd'        # 【缺失补全】时间频率，无时间标记时设为d(天)/h(小时)/None均可
            })
            configs.append(config)
        return configs

    def generate_random_configs(self, n_trials=30):
        configs = []
        for _ in range(n_trials):
            config = {}
            for key, dist in self.search_space.items():
                if dist['type'] == 'choice':
                    config[key] = random.choice(dist['values'])
                elif dist['type'] == 'uniform':
                    config[key] = random.uniform(dist['min'], dist['max'])
                elif dist['type'] == 'loguniform':
                    config[key] = 10 ** random.uniform(np.log10(dist['min']), np.log10(dist['max']))
            # 【核心补充】：补全模型必传的固定参数，包括新增的embed/freq
            config.update({
                'seq_len': self.seq_len,
                'pred_len': self.pred_len,
                'c_in': self.c_in,
                'activation': 'gelu',
                'output_attention': False,
                'factor': 5,
                'use_norm': True,
                'class_strategy': 'projection',
                'embed': 'fixed',  # 【缺失补全】
                'freq': 'd'        # 【缺失补全】
            })
            configs.append(config)
        return configs

# ===================== 保留：iTransformer模型配置类（自动兼容所有参数，无修改） =====================
class Configs:
    """模型配置类：自动加载超参字典所有参数，包括新增的embed/freq"""
    def __init__(self, seq_len, pred_len, c_in, config_dict=None):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_in = c_in
        if config_dict:
            for key, value in config_dict.items():
                setattr(self, key, value)
        else:
            # 默认配置：适配7549样本+8特征，含embed/freq默认值
            self.d_model = 128
            self.n_heads = 8
            self.e_layers = 2
            self.d_ff = 1024
            self.dropout = 0.1
            self.activation = 'gelu'
            self.output_attention = False
            self.factor = 5
            self.use_norm = True
            self.class_strategy = 'projection'
            self.embed = 'fixed'  # 默认嵌入类型
            self.freq = 'd'       # 默认时间频率

# ===================== 修正：训练函数【核心修复model调用参数不匹配问题】 =====================
def train_model_with_config(config_dict, train_loader, val_loader, device,
                            epochs=100, patience=10, trial_id=0, save_dir=".", seed=42):
    """
    带早停的iTransformer训练函数
    【核心修复】：model(x) → model(x_enc, x_mark_enc, x_dec, x_mark_dec)，传4个参数（适配模型forward）
    """
    set_global_seed(seed)

    # 初始化模型配置和模型
    configs = Configs(
        seq_len=config_dict['seq_len'],
        pred_len=config_dict['pred_len'],
        c_in=config_dict['c_in'],
        config_dict=config_dict
    )
    model = Model(configs).to(device)

    # 损失函数+优化器
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config_dict.get('learning_rate', 1e-4),
        weight_decay=config_dict.get('weight_decay', 1e-5)
    )

    # 训练参数初始化
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []

    # 训练循环
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            # 【核心修复】：构造空的时间标记和解码输入，适配模型4个参数的forward
            # x_mark_enc/x_mark_dec：无时间标记，构造与x形状匹配的零张量（B, seq_len, 0）
            # x_dec：iTransformer是Encoder-only，无需实际内容，构造空张量即可
            B, L, C = x.shape  # B:批次大小, L:seq_len, C:特征数
            x_mark_enc = torch.zeros(B, L, 0).to(device)  # 空时间标记
            x_dec = torch.zeros(B, configs.pred_len, C).to(device)  # 空解码输入
            x_mark_dec = torch.zeros(B, configs.pred_len, 0).to(device)  # 空解码时间标记

            # 【修复后】调用模型，传4个参数，与forward要求一致
            outputs = model(x, x_mark_enc, x_dec, x_mark_dec)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                # 【同样修复】验证阶段也需要传4个参数
                B, L, C = x.shape
                x_mark_enc = torch.zeros(B, L, 0).to(device)
                x_dec = torch.zeros(B, configs.pred_len, C).to(device)
                x_mark_dec = torch.zeros(B, configs.pred_len, 0).to(device)
                outputs = model(x, x_mark_enc, x_dec, x_mark_dec)
                loss = criterion(outputs, y)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            model_save_path = os.path.join(save_dir, f"best_model_trial_{trial_id}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config_dict,
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'seed': seed,
            }, model_save_path)
        else:
            patience_counter += 1

        # 早停检查
        if patience_counter >= patience:
            print(f"  早停在 Epoch {epoch + 1}")
            break

        # 打印训练进度
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

    return {
        'trial_id': trial_id,
        'config': config_dict,
        'best_val_loss': best_val_loss,
        'final_val_loss': val_loss,
        'final_train_loss': train_loss,
        'epochs_completed': epoch + 1,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'seed': seed,
    }

# ===================== 保留：超参调优主函数（无修改，自动适配所有修正） =====================
def hyperparameter_tuning(X, y, search_mode='grid', n_trials=None, epochs=100, patience=10,
                          val_ratio=0.2, seed=42, name='iTransformer'):
    """
    适配现成X(7549,30,8)/y(7549,10,8)，时序顺序切分，无未来信息泄露
    所有修正已在子函数中完成，本函数无需修改
    """
    # 自动解析核心参数
    N, seq_len, c_in = X.shape
    _, pred_len, _ = y.shape
    print(f"✅ 自动解析数据形状 | X:{X.shape} | y:{y.shape}")
    print(f"✅ 核心参数：样本数{N} | 序列长{seq_len} | 预测长{pred_len} | 特征数{c_in}")

    # 创建保存目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"hyperparameter_results_{name}_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    # 设备检测
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ 调优开始 | 设备: {DEVICE} | 结果保存: {save_dir} | 全局Seed: {seed}")
    print(f"✅ 调优模式: {search_mode} | 预设试验数: {n_trials if n_trials else '全部'}")
    print("=" * 80)

    # 生成调优配置
    hp_config = HyperparameterConfig(seq_len=seq_len, pred_len=pred_len, c_in=c_in, search_mode=search_mode)
    set_global_seed(seed)
    if search_mode == 'grid':
        all_configs = hp_config.generate_grid_configs()
        if n_trials and isinstance(n_trials, int) and n_trials < len(all_configs):
            all_configs = all_configs[:n_trials]
    else:
        all_configs = hp_config.generate_random_configs(n_trials=n_trials or 30)
    print(f"🔍 生成有效调优配置数: {len(all_configs)} | 即将开始逐组训练")
    print("=" * 80)

    # 时序顺序切分数据集
    full_dataset = TSXYDataset(X, y)
    full_size = len(full_dataset)
    train_size = int((1 - 2*val_ratio) * full_size)
    val_size = int(full_size*val_ratio)
    assert val_size > 0, f"验证集样本数为0！请减小val_ratio（当前{val_ratio}）"
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, train_size+val_size))
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    print(f"✅ 时序顺序切分 | 训练集{len(train_dataset)} | 验证集{len(val_dataset)}")
    print("=" * 80)

    # 遍历配置训练
    all_results = []
    best_result = None
    for trial_id, config in enumerate(all_configs):
        print(f"\n🔬 试验 {trial_id + 1}/{len(all_configs)} | Seed: {seed}")
        print(f"📌 模型配置: d_model={config['d_model']}, n_heads={config['n_heads']}, e_layers={config['e_layers']}")
        print(f"📌 训练配置: lr={config['learning_rate']:.6f}, batch={config['batch_size']}")

        try:
            train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
            val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)

            trial_result = train_model_with_config(
                config_dict=config,
                train_loader=train_loader,
                val_loader=val_loader,
                device=DEVICE,
                epochs=epochs,
                patience=patience,
                trial_id=trial_id,
                save_dir=save_dir,
                seed=seed
            )

            all_results.append(trial_result)
            if best_result is None or trial_result['best_val_loss'] < best_result['best_val_loss']:
                best_result = trial_result
                print(f"🎉 新最佳结果！验证损失: {trial_result['best_val_loss']:.6f}（试验#{trial_id}）")

            # 保存单试验结果
            with open(os.path.join(save_dir, f"trial_{trial_id}_result.json"), 'w', encoding='utf-8') as f:
                json.dump(trial_result, f, indent=2, default=str)

            # 保存中间汇总
            if (trial_id + 1) % 5 == 0:
                interim_summary = {
                    'update_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'completed_trials': trial_id + 1,
                    'best_result': best_result,
                    'all_completed_results': all_results,
                }
                with open(os.path.join(save_dir, "interim_summary.json"), 'w', encoding='utf-8') as f:
                    json.dump(interim_summary, f, indent=2, default=str)

        except Exception as e:
            error_info = f"试验#{trial_id}失败: {str(e)[:200]}"
            print(f"❌ {error_info}")
            all_results.append({'trial_id': trial_id, 'status': 'failed', 'error': error_info, 'seed': seed})
            continue

    # 保存最终汇总
    final_summary = {
        'basic_info': {
            'X_shape': X.shape, 'y_shape': y.shape, 'seq_len': seq_len, 'pred_len': pred_len, 'c_in': c_in,
            'val_ratio': val_ratio, 'train_samples': len(train_dataset), 'val_samples': len(val_dataset),
            'search_mode': search_mode, 'total_trials': len(all_configs),
            'successful_trials': len([r for r in all_results if r.get('status') != 'failed']),
            'device': str(DEVICE), 'seed': seed, 'timestamp': timestamp
        },
        'best_result': best_result,
        'all_trials_results': all_results
    }
    with open(os.path.join(save_dir, "final_summary.json"), 'w', encoding='utf-8') as f:
        json.dump(final_summary, f, indent=2, default=str)

    # 打印调优结果
    print("\n" + "=" * 80)
    print("📊 iTransformer超参调优完成！【无参数报错，时序顺序切分】")
    print("=" * 80)
    if best_result:
        print(f"🏆 最佳试验ID: #{best_result['trial_id']} | 最佳验证损失: {best_result['best_val_loss']:.6f}")
        print(f"🏆 最优核心配置:")
        for k in ['d_model', 'n_heads', 'e_layers', 'learning_rate', 'batch_size']:
            print(f"  • {k}: {best_result['config'][k]}")
    else:
        print("❌ 无成功试验，请检查模型路径/数据形状")
    print(f"\n📁 所有结果保存至: {os.path.abspath(save_dir)}")

    return all_results, best_result, save_dir