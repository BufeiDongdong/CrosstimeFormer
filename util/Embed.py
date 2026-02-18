import torch
import torch.nn as nn
import math

class Endogenous_embedding(nn.Module):
    """
    适配你的内生数据结构：[B, V=1, T=4]
    iTransformer核心：对每个变量的时间序列（T=4）做embedding → T→d_model
    """
    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        # 核心：in_features=时间步长度T=4（你的数据中每个变量的时间步是4）
        self.value_embedding = nn.Linear(c_in, d_model)  
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        """
        Args:
            x: [B, V=1, T=4] - 你的内生数据（已是iTransformer要求的[B,V,T]）
            x_mark: None / [B, V=1, T=1] - 时间特征（暂设为None）
        Returns:
            [B, V=1, d_model] - 嵌入结果
        """
        # 关键：删掉重复的permute！你的数据已经是[B,V,T]，无需转换
        # x = x.permute(0,2,1)  # 这行彻底删掉！
        
        #if x_mark is None:
            # x.shape=[B,1,4]，最后一维=T=4（匹配in_features=4）
        x = self.value_embedding(x)  # [B,1,4] → [B,1,d_model]（正确！）
        #else:
            # 若后续加时间特征，在Variate维度拼接（iTransformer逻辑）
            #x = torch.cat([x, x_mark], dim=1)  # [B,1+1,4]
            #x = self.value_embedding(x)
        
        return self.dropout(x)

class Exogenous_embedding(nn.Module):
    """
    适配你的外生数据结构：[B, V=38, N=12, T=4]
    """
    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        # in_features=时间步长度T=4
        self.value_embedding = nn.Linear(c_in, d_model)  
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        """
        Args:
            x: [B, V=38, N=12, T=4] - 你的外生数据
            x_mark: None（暂设为None）
        Returns:
            [B, V=38, N=12, d_model] - 嵌入结果
        """
        B, V, N, T = x.shape
        # 保留你的reshape逻辑，但确保最后一维=T=4
        x_reshaped = x.reshape(B*V*N, T)  # [B*38*12, 4] → 最后一维=T=4
        x_embeded = self.value_embedding(x_reshaped)  # [B*38*12, d_model]
        x_embeded = x_embeded.reshape(B, V, N, -1)  # [B,38,12,d_model]
        
        return self.dropout(x_embeded)

class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            # the potential to take covariates (e.g. timestamps) as tokens
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)
