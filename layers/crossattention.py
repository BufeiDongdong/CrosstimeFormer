import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class IndependentCrossAttention(nn.Module):
    """
    独立处理每个外生变量的Cross Attention
    每个外生变量独立与内生变量计算注意力
    """
    def __init__(self, d_model, in_head=1, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.in_head = in_head
        
        # 根据n_head调整head_dim
        if in_head > 1:
            assert d_model % in_head == 0, f"d_model({d_model})必须能被n_head({in_head})整除"
            self.head_dim = d_model // in_head
            self.use_multihead = True
        else:
            self.head_dim = d_model
            self.use_multihead = False
            print('IndependentCrossAttention正常运作')
        # 投影层 - 这些是共享的，但每个外生变量会独立计算
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, endogenous, exogenous, return_weights=False):
        """
        Args:
            endogenous: [batch_size, 1, d_model] - 内生变量
            exogenous: [batch_size, num_exog, 12, d_model] - N个外生变量
        Returns:
            outputs: [batch_size, num_exog, d_model] - N个输出token
            all_weights: [batch_size, num_exog, n_head, 1, 12] - 注意力权重(如果return_weights=True)
        """
        batch_size = exogenous.size(0)
        num_exog = exogenous.size(1)  # N
        seq_len = 12
        
        outputs = []
        all_weights = []
        
        # 对每个外生变量独立处理
        for i in range(num_exog):
            # 获取当前外生变量
            current_exog = exogenous[:, i, :, :]  # [B, 12, d]
            
            # 投影
            Q = self.W_q(endogenous)  # [B, 1, d]
            K = self.W_k(current_exog)  # [B, 12, d]
            V = self.W_v(current_exog)  # [B, 12, d]
            
            if self.use_multihead and self.in_head > 1:
                # ================= 多头注意力实现 =================
                # 分割多头
                Q = Q.view(batch_size, 1, self.in_head, self.head_dim).transpose(1, 2)  # [B, in_head, 1, head_dim]
                K = K.view(batch_size, seq_len, self.in_head, self.head_dim).transpose(1, 2)  # [B, in_head, 12, head_dim]
                V = V.view(batch_size, seq_len, self.in_head, self.head_dim).transpose(1, 2)  # [B, in_head, 12, head_dim]
                
                # 计算注意力分数
                scale = 1.0 / math.sqrt(self.head_dim)
                scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B, n_head, 1, 12]
                
                # 注意力权重
                attn_weights = F.softmax(scores, dim=-1)
                attn_weights = self.dropout(attn_weights)
                
                # 应用注意力
                context = torch.matmul(attn_weights, V)  # [B, n_head, 1, head_dim]
                
                # 合并多头
                context = context.transpose(1, 2).contiguous().view(batch_size, 1, self.d_model)
            else:
                # ================= 单头注意力实现 =================
                # 计算注意力分数
                scale = 1.0 / math.sqrt(self.d_model)
                scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B, 1, 12]
                
                # 注意力权重
                attn_weights = F.softmax(scores, dim=-1)
                attn_weights = self.dropout(attn_weights)
                
                # 应用注意力
                context = torch.matmul(attn_weights, V)  # [B, 1, d]
            # 输出投影
            output = self.W_o(context)  # [B, 1, d]
            
            # 残差连接
            output = output.squeeze(1) + endogenous.squeeze(1)
            
            outputs.append(output)
            if return_weights:
                all_weights.append(attn_weights)
        
        # 堆叠输出: list of [B, d] -> [B, N, d]
        outputs = torch.stack(outputs, dim=1)
        
        if return_weights:
            # 堆叠权重: list of [B, n_head, 1, 12] -> [B, N, n_head, 1, 12]
            all_weights = torch.stack(all_weights, dim=1)
            return outputs, all_weights
        
        return outputs


class EfficientIndependentCrossAttention(nn.Module):
    """
    高效版本的独立Cross Attention
    使用批处理并行计算，但保持外生变量间的独立性
    """
    def __init__(self, d_model, n_head=1, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        
        # 根据n_head调整head_dim
        if n_head > 1:
            assert d_model % n_head == 0, f"d_model({d_model})必须能被n_head({n_head})整除"
            self.head_dim = d_model // n_head
            self.use_multihead = True
        else:
            self.head_dim = d_model
            self.use_multihead = False
        
        # 投影层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, endogenous, exogenous, return_weights=False):
        """
        高效并行实现，但保持外生变量间的独立性
        
        Args:
            endogenous: [B, 1, d]
            exogenous: [B, N, 12, d]
        Returns:
            outputs: [B, N, d]
        """
        batch_size = exogenous.size(0)
        num_exog = exogenous.size(1)  # N
        seq_len = 12
        
        # 扩展内生变量: [B, 1, d] -> [B, N, 1, d]
        endogenous_expanded = endogenous.unsqueeze(1).expand(-1, num_exog, -1, -1)
        
        # 重塑外生变量: [B, N, 12, d] -> [B, N, 12, d]
        # 保持维度不变，但我们将通过重塑来并行计算
        
        # 投影
        Q = self.W_q(endogenous_expanded)  # [B, N, 1, d]
        K = self.W_k(exogenous)  # [B, N, 12, d]
        V = self.W_v(exogenous)  # [B, N, 12, d]
        
        # 重塑以并行计算所有外生变量
        # 将B和N维度合并: [B, N, ...] -> [B*N, ...]
        B_N = batch_size * num_exog
        
        if self.use_multihead and self.n_head > 1:
            # ================= 多头注意力实现 =================
            # 重塑Q: [B, N, 1, d] -> [B*N, 1, d] -> [B*N, 1, n_head, head_dim] -> [B*N, n_head, 1, head_dim]
            Q = Q.reshape(B_N, 1, self.d_model)
            Q = Q.view(B_N, 1, self.n_head, self.head_dim).transpose(1, 2)
            
            # 重塑K和V: [B, N, 12, d] -> [B*N, 12, d] -> [B*N, 12, n_head, head_dim] -> [B*N, n_head, 12, head_dim]
            K = K.reshape(B_N, seq_len, self.d_model)
            K = K.view(B_N, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            
            V = V.reshape(B_N, seq_len, self.d_model)
            V = V.view(B_N, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            
            # 计算注意力分数
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B*N, n_head, 1, 12]
            
            # 注意力权重
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            # 应用注意力
            context = torch.matmul(attn_weights, V)  # [B*N, n_head, 1, head_dim]
            
            # 合并多头
            context = context.transpose(1, 2).reshape(B_N, 1, self.d_model)
            
        else:
            # ================= 单头注意力实现 =================
            # 重塑Q: [B, N, 1, d] -> [B*N, 1, d]
            Q = Q.reshape(B_N, 1, self.d_model)
            
            # 重塑K和V: [B, N, 12, d] -> [B*N, 12, d]
            K = K.reshape(B_N, seq_len, self.d_model)
            V = V.reshape(B_N, seq_len, self.d_model)
            
            # 计算注意力分数
            scale = 1.0 / math.sqrt(self.d_model)
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B*N, 1, 12]
            
            # 注意力权重
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            # 应用注意力
            context = torch.matmul(attn_weights, V)  # [B*N, 1, d]
        
        # 输出投影
        output = self.W_o(context)  # [B*N, 1, d]
        
        # 残差连接
        endogenous_flat = endogenous_expanded.reshape(B_N, 1, self.d_model)
        output = output + endogenous_flat.squeeze(1)
        
        # 重塑回原始维度: [B*N, d] -> [B, N, d]
        output = output.reshape(batch_size, num_exog, self.d_model)
        
        if return_weights:
            # 重塑权重
            if self.use_multihead and self.n_head > 1:
                # [B*N, n_head, 1, 12] -> [B, N, n_head, 1, 12]
                attn_weights = attn_weights.reshape(batch_size, num_exog, self.n_head, 1, seq_len)
            else:
                # [B*N, 1, 12] -> [B, N, 1, 12]
                attn_weights = attn_weights.reshape(batch_size, num_exog, 1, seq_len)
            
            return output, attn_weights
        
        return output


class MultiExogenousCrossAttention(nn.Module):
    """
    完整的多外生变量Cross Attention模块
    支持不同聚合策略
    """
    def __init__(self, d_model, n_head=1, dropout=0.1, mode='independent'):
        """
        mode: 
            'independent' - 每个外生变量独立处理（循环）
            'efficient' - 高效并行处理
            'shared' - 共享注意力权重（实验性）
        """
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.mode = mode
        
        if mode == 'independent':
            self.attention = IndependentCrossAttention(d_model, n_head, dropout)
        elif mode == 'efficient':
            self.attention = EfficientIndependentCrossAttention(d_model, n_head, dropout)
        elif mode == 'shared':
            # 实验性：所有外生变量共享相同的注意力模式
            self.attention = SharedAttentionCrossAttention(d_model, n_head, dropout)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def forward(self, endogenous, exogenous, return_weights=False):
        return self.attention(endogenous, exogenous, return_weights)
    
    def get_attention_patterns(self, endogenous, exogenous):
        """
        获取所有外生变量的注意力模式
        """
        _, weights = self.attention(endogenous, exogenous, return_weights=True)
        return weights


class SharedAttentionCrossAttention(nn.Module):
    """
    实验性：所有外生变量共享相同的注意力权重计算
    但独立进行值加权
    """
    def __init__(self, d_model, n_head=1, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        
        if n_head > 1:
            assert d_model % n_head == 0, f"d_model({d_model})必须能被n_head({n_head})整除"
            self.head_dim = d_model // n_head
            self.use_multihead = True
        else:
            self.head_dim = d_model
            self.use_multihead = False
        
        # 共享的Q、K投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        
        # 每个外生变量独立的V投影
        self.W_v_list = nn.ModuleList()
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, endogenous, exogenous, return_weights=False):
        batch_size = exogenous.size(0)
        num_exog = exogenous.size(1)
        seq_len = 12
        
        # 计算共享的注意力权重
        Q = self.W_q(endogenous)  # [B, 1, d]
        
        # 平均所有外生变量的K
        K_all = self.W_k(exogenous)  # [B, N, 12, d]
        K_mean = K_all.mean(dim=1)  # [B, 12, d]
        
        if self.use_multihead and self.n_head > 1:
            # 多头实现
            Q = Q.view(batch_size, 1, self.n_head, self.head_dim).transpose(1, 2)  # [B, n_head, 1, head_dim]
            K_mean = K_mean.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)  # [B, n_head, 12, head_dim]
            
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(Q, K_mean.transpose(-2, -1)) * scale  # [B, n_head, 1, 12]
            
            # 共享的注意力权重
            shared_weights = F.softmax(scores, dim=-1)
            shared_weights = self.dropout(shared_weights)
            
            outputs = []
            for i in range(num_exog):
                # 每个外生变量独立处理
                V = self._get_v_projection(i)(exogenous[:, i, :, :])  # [B, 12, d]
                V = V.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)  # [B, n_head, 12, head_dim]
                
                context = torch.matmul(shared_weights, V)  # [B, n_head, 1, head_dim]
                context = context.transpose(1, 2).contiguous().view(batch_size, 1, self.d_model)
                
                # 输出投影
                output = context.squeeze(1) + endogenous.squeeze(1)
                outputs.append(output)
            
            outputs = torch.stack(outputs, dim=1)
            
            if return_weights:
                # 扩展权重到所有外生变量
                expanded_weights = shared_weights.unsqueeze(1).expand(-1, num_exog, -1, -1, -1)
                return outputs, expanded_weights
            
            return outputs
        
        else:
            # 单头实现
            scale = 1.0 / math.sqrt(self.d_model)
            scores = torch.matmul(Q, K_mean.transpose(-2, -1)) * scale  # [B, 1, 12]
            
            shared_weights = F.softmax(scores, dim=-1)
            shared_weights = self.dropout(shared_weights)
            
            outputs = []
            for i in range(num_exog):
                V = self._get_v_projection(i)(exogenous[:, i, :, :])  # [B, 12, d]
                context = torch.matmul(shared_weights, V)  # [B, 1, d]
                output = context.squeeze(1) + endogenous.squeeze(1)
                outputs.append(output)
            
            outputs = torch.stack(outputs, dim=1)
            
            if return_weights:
                expanded_weights = shared_weights.unsqueeze(1).expand(-1, num_exog, -1, -1)
                return outputs, expanded_weights
            
            return outputs
    
    def _get_v_projection(self, idx):
        """获取第idx个外生变量的V投影"""
        if idx >= len(self.W_v_list):
            # 动态创建新的投影层
            new_proj = nn.Linear(self.d_model, self.d_model).to(next(self.parameters()).device)
            self.W_v_list.append(new_proj)
        return self.W_v_list[idx]