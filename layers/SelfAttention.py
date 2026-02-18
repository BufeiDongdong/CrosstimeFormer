import torch
import torch.nn as nn
import numpy as np
from math import sqrt

class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)





class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                 d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta
        )
        out = out.view(B, L, -1)

        return self.out_projection(out), attn


class MultivariateAttention(nn.Module):
    """
    多变量注意力：融合内生变量token + 外生变量token列表做跨变量多头交互
    基于你提供的AttentionLayer+FullAttention实现
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        # 初始化FullAttention（mask_flag设为False，因为是跨变量交互而非时序因果）
        full_att = FullAttention(
            mask_flag=False,
            factor=5,
            attention_dropout=dropout,
            output_attention=False
        )
        # 用你的AttentionLayer封装FullAttention，实现多头逻辑
        self.attention_layer = AttentionLayer(
            attention=full_att,
            d_model=d_model,
            n_heads=n_heads
        )

    def forward(self, endog_token, exog_tokens):
        """
        Args:
            endog_token: [batch_size, 1, d_model] - 内生变量token
            exog_tokens: [batch_size, num_exog, d_model] - 外生变量token列表（ICA输出）
        Returns:
            updated_endog: [batch_size, 1, d_model] - 交互后更新的内生变量token
        """
        # 拼接变量：内生(1个) + 外生(N个) → [B, 1+num_exog, d_model]
        all_tokens = torch.cat([endog_token, exog_tokens], dim=1)
        
        # 自注意力交互：Q=内生变量，K/V=所有变量（跨变量交互核心）
        # attn_mask=None（无因果掩码，因为是跨变量而非时序）
        updated_endog, _ = self.attention_layer(
            queries=endog_token,    # Q：内生变量 [B,1,d_model]
            keys=all_tokens,        # K：所有变量 [B,1+N,d_model]
            values=all_tokens,      # V：所有变量 [B,1+N,d_model]
            attn_mask=None
        )
        
        # 残差连接：保留原始内生变量信息
        updated_endog = updated_endog + endog_token
        return updated_endog