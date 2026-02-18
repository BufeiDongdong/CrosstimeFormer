# ===================== 绘图库导入（仅依赖matplotlib，无自定义模块） =====================
import matplotlib.pyplot as plt


# ===================== 训练/验证集预测-真实值对比绘图（原始尺度，适配项目指标输出） =====================
def plot_comparison(train_pred, train_true, train_metrics, val_pred, val_true, val_metrics,
                    train_sample_num, val_sample_num, save_name="EXCHANGE_pred_vs_true_original_scale.png",
                    figsize=(16, 6), dpi=300):
    """
    绘制训练集+验证集 预测值VS真实值对比图（原始尺度），保留原配色/样式，自动保存高清图片
    Args:
        train_pred: 训练集展平预测值（np.ndarray，原始尺度，来自util.metrics.get_pred_true_metrics）
        train_true: 训练集展平真实值（np.ndarray，原始尺度，来自util.metrics.get_pred_true_metrics）
        train_metrics: 训练集指标字典（mape/mae/rmse，来自util.metrics.get_pred_true_metrics）
        val_pred: 验证集展平预测值（np.ndarray，原始尺度，来自util.metrics.get_pred_true_metrics）
        val_true: 验证集展平真实值（np.ndarray，原始尺度，来自util.metrics.get_pred_true_metrics）
        val_metrics: 验证集指标字典（mape/mae/rmse，来自util.metrics.get_pred_true_metrics）
        train_sample_num: 训练集实际绘图样本数（来自util.metrics.get_pred_true_metrics的actual_sample_num）
        val_sample_num: 验证集实际绘图样本数（来自util.metrics.get_pred_true_metrics的actual_sample_num）
        save_name (str, 可选): 图片保存文件名（含后缀），默认保持原有名称
        figsize (tuple, 可选): 画布大小，默认(16,6)
        dpi (int, 可选): 图片分辨率，默认300（高清）
    Returns:
        None: 直接保存图片到项目根目录，打印保存提示
    """
    # 解决matplotlib负号显示异常问题（仅作用于当前绘图，不全局影响）
    plt.rcParams["axes.unicode_minus"] = False
    # 设置全局字体（可选，避免中文乱码，若标题无中文可注释）
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial']

    # 创建1行2列画布，保持原布局
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # 训练集子图：原始尺度真实值VS预测值（保留原配色/线型/样式）
    ax1.plot(range(train_sample_num), train_true,
             label=f"True Value (MAPE={train_metrics['mape']:.2f}%)",
             color="#2E86AB", linewidth=2)
    ax1.plot(range(train_sample_num), train_pred, label="Predicted Value",
             color="#E63946", linewidth=1.5, linestyle="--")
    ax1.set_title("Training Set - True vs Predicted (Original Scale)",
                  fontsize=14, fontweight="bold")
    ax1.set_xlabel("Sample Index"), ax1.set_ylabel("Value (Original Scale)")
    ax1.legend(), ax1.grid(alpha=0.3)  # 网格透明化，更美观

    # 验证集子图：原始尺度真实值VS预测值（与训练集样式统一）
    ax2.plot(range(val_sample_num), val_true,
             label=f"True Value (MAPE={val_metrics['mape']:.2f}%)",
             color="#2E86AB", linewidth=2)
    ax2.plot(range(val_sample_num), val_pred, label="Predicted Value",
             color="#E63946", linewidth=1.5, linestyle="--")
    ax2.set_title("Validation Set - True vs Predicted (Original Scale)",
                  fontsize=14, fontweight="bold")
    ax2.set_xlabel("Sample Index"), ax2.set_ylabel("Value (Original Scale)")
    ax2.legend(), ax2.grid(alpha=0.3)

    # 紧凑布局+保存高清图片+关闭画布（释放内存）
    plt.tight_layout()
    plt.savefig(save_name, dpi=dpi, bbox_inches='tight')  # bbox_inches='tight'防止标题/标签被裁剪
    plt.close(fig)  # 显式关闭画布，避免matplotlib内存泄漏

    # 打印保存提示，与项目其他模块提示风格统一
    print(f"✅ 原始尺度预测对比图已保存：{save_name}（分辨率{dpi}DPI）")