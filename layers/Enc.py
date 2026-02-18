import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from layers.crossattention import IndependentCrossAttention
from layers.SelfAttention import FullAttention, AttentionLayer , MultivariateAttention 

class FFN(nn.Module):
    """前馈网络（Encoder第4层）"""
    def __init__(self, d_model, d_ff=2048, dropout=0.1, activation="gelu"):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        """
        Args:
            x: [batch_size, 1, d_model] - 仅内生变量token
        Returns:
            out: [batch_size, 1, d_model] - FFN变换后的内生变量
        """
        # 维度变换适配Conv1d：[B,1,d_model] → [B,d_model,1]
        y = x.transpose(-1, 1)
        y = self.dropout(self.activation(self.conv1(y)))
        y = self.dropout(self.conv2(y))
        # 维度还原：[B,d_model,1] → [B,1,d_model]
        y = y.transpose(-1, 1)
        # 残差连接
        out = x + y
        return out

# 补充单轮Encoder模块（适配iTransformer风格）
class EncoderLayer(nn.Module):
    """单轮Encoder模块（5个子层）"""
    def __init__(self, configs):
        super(EncoderLayer, self).__init__()
        # 子层1：IndependentCrossAttention（你的自定义实现）
        self.ica = IndependentCrossAttention(
            d_model=configs.d_model,
            in_head=configs.in_head,
            dropout=configs.dropout
        )
        # 子层2：MultivariateAttention（基于你的AttentionLayer+FullAttention）
        self.mva = MultivariateAttention(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            dropout=configs.dropout
        )
        # 子层3/5：LayerNorm
        self.norm1 = nn.LayerNorm(configs.d_model)
        self.norm2 = nn.LayerNorm(configs.d_model)
        # 子层4：FFN
        self.ffn = FFN(
            d_model=configs.d_model,
            d_ff=configs.d_ff,
            dropout=configs.dropout,
            activation=configs.activation
        )
        self.dropout = nn.Dropout(configs.dropout)
    def forward(self, endog_token, exog_embed):
        """
        Args:
            endog_token: [batch_size, 1, d_model] - 当前轮内生变量token
            exog_embed: [batch_size, num_exog, 12, d_model] - 初始embed的外生变量（复用）
        Returns:
            updated_endog: [batch_size, 1, d_model] - 本轮Encoder更新后的内生变量
        """

        residual = endog_token  # 保存注意力层的原始输入
        # 子层1：IndependentCrossAttention → 外生变量token列表
        exog_tokens = self.ica(endog_token, exog_embed)  # [B, num_exog, d_model]
        
        # 子层2：MultivariateAttention → 更新内生变量
        endog_token = self.mva(endog_token, exog_tokens)  # [B,1,d_model]
        endog_token=residual+self.dropout(endog_token)
        # 子层3：LayerNorm
        endog_token = self.norm1(endog_token)
        
        # 子层4：FFN
        residual = endog_token  # 保存注意力层的原始输入
        endog_token = residual+self.dropout(self.ffn(endog_token))
        
        # 子层5：LayerNorm
        endog_token = self.norm2(endog_token)
        
        return endog_token


# 补充单轮Encoder模块（适配iTransformer风格）
class EncoderLayer_ica1(nn.Module):
    """单轮Encoder模块（5个子层）"""

    def __init__(self, configs):
        super(EncoderLayer_ica1, self).__init__()
        # 子层1：IndependentCrossAttention（你的自定义实现）
        self.ica = IndependentCrossAttention(
            d_model=configs.d_model,
            in_head=configs.in_head,
            dropout=configs.dropout
        )
        # 子层2：MultivariateAttention（基于你的AttentionLayer+FullAttention）
        self.mva = MultivariateAttention(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            dropout=configs.dropout
        )
        # 子层3/5：LayerNorm
        self.norm1 = nn.LayerNorm(configs.d_model)
        self.norm2 = nn.LayerNorm(configs.d_model)
        # 子层4：FFN
        self.ffn = FFN(
            d_model=configs.d_model,
            d_ff=configs.d_ff,
            dropout=configs.dropout,
            activation=configs.activation
        )
        self.dropout = nn.Dropout(configs.dropout)

    def forward(self, endog_token, exog_embed):
        """
        Args:
            endog_token: [batch_size, 1, d_model] - 当前轮内生变量token
            exog_embed: [batch_size, num_exog, 12, d_model] - 初始embed的外生变量（复用）
        Returns:
            updated_endog: [batch_size, 1, d_model] - 本轮Encoder更新后的内生变量
        """

        residual = endog_token  # 保存注意力层的原始输入
        # 子层1：IndependentCrossAttention → 外生变量token列表
        exog_tokens = self.ica(endog_token, exog_embed)  # [B, num_exog, d_model]

        # 子层2：MultivariateAttention → 更新内生变量
        endog_token = self.mva(endog_token, exog_tokens)  # [B,1,d_model]
        endog_token = residual + self.dropout(endog_token)
        # 子层3：LayerNorm
        endog_token = self.norm1(endog_token)

        # 子层4：FFN
        residual = endog_token  # 保存注意力层的原始输入
        endog_token = residual + self.dropout(self.ffn(endog_token))

        # 子层5：LayerNorm
        endog_token = self.norm2(endog_token)

        return endog_token