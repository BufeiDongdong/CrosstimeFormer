# ===================== 必须补全：模型依赖的所有导入 =====================
# PyTorch核心库
import torch
import torch.nn as nn
# 自定义嵌入层（来自util/Embed）
from util.Embed import Endogenous_embedding, Exogenous_embedding
# 自定义编码器层（来自layers/Enc）
from layers.Enc import EncoderLayer_ica1
from layers.crossattention import IndependentCrossAttention

# ===================== 自定义模型类（原代码完全不变） =====================
class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.class_strategy = configs.class_strategy
        self.ica = IndependentCrossAttention(
            d_model=configs.d_model,
            in_head=configs.in_head,
            dropout=configs.dropout
        )
        # 嵌入层（内生+外生，仅执行一次）
        self.endog_embedding = Endogenous_embedding(
            c_in=configs.c_in_endog,
            d_model=configs.d_model,
            dropout=configs.dropout
        )
        self.exog_embedding = Exogenous_embedding(
            c_in=configs.c_in_exog,
            d_model=configs.d_model,
            dropout=configs.dropout
        )
        # 编码器（堆叠e_layers轮EncoderLayer）
        self.encoder = nn.ModuleList([
            EncoderLayer_ica1(configs) for _ in range(configs.e_layers)
        ])

        # 投影层（映射到预测长度）
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_endog, x_mark_endog, x_exog, x_mark_exog):
        """核心预测逻辑（参照iTransformer的forecast方法）"""
        # 模型内归一化（仅对内生变量，参照iTransformer逻辑）
        if self.use_norm:
            # 调整内生变量维度适配归一化：[B, Time, Variate] → [B, Variate, Time]
            x_endog_norm = x_endog.permute(0, 2, 1)
            means = x_endog_norm.mean(1, keepdim=True).detach()  # [B,1,Time]
            x_endog_norm = x_endog_norm - means
            stdev = torch.sqrt(torch.var(x_endog_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_endog_norm /= stdev
            # 还原维度：[B, Variate, Time] → [B, Time, Variate]
            x_endog = x_endog_norm.permute(0, 2, 1)

        B = x_endog.shape[0]  # B:批次

        # 嵌入层（仅执行一次）：内生+外生变量嵌入
        # 内生嵌入：[B, Time, Variate] → [B, Variate, d_model] → 调整为[B,1,d_model]
        endog_emb = self.endog_embedding(x_endog, x_mark_endog)  # [B, Variate, d_model]
        endog_emb = endog_emb[:, 0:1, :]  # [B,1,d_model]（取第一个variate，可按业务调整）

        # 外生嵌入：[B, V, N, p] → [B, V, N, d_model]（全程复用）
        exog_emb = self.exog_embedding(x_exog, x_mark_exog)  # [B, num_exog, 12, d_model]
        exog_emb=self.ica(endog_emb, exog_emb)
        # 编码器（执行e_layers次，仅更新内生变量）
        current_endog = endog_emb
        attns = None  # 预留注意力存储（若需要输出）
        for encoder_layer in self.encoder:
            current_endog = encoder_layer(current_endog, exog_emb)

        # 投影层：[B,1,d_model] → [B,1,pred_len] → 转置为[B,pred_len,1]
        dec_out = self.projector(current_endog).permute(0, 2, 1)  # [B, pred_len, 1]

        # 反归一化（参照iTransformer逻辑）
        if self.use_norm:
            # 适配维度：stdev/means [B,1,Time] → [B,1,1]（取均值）
            stdev = stdev.mean(-1, keepdim=True)  # [B,1,1]
            means = means.mean(-1, keepdim=True)  # [B,1,1]
            dec_out = dec_out * (stdev.repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means.repeat(1, self.pred_len, 1))

        return dec_out, attns

    def forward(self, x_endog, x_mark_endog, x_exog, x_mark_exog, mask=None):
        """模型前向入口（参照iTransformer的forward方法）"""
        dec_out, attns = self.forecast(x_endog, x_mark_endog, x_exog, x_mark_exog)

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]  # [B, PRED_LEN, 1]