import time
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.init import xavier_uniform_, xavier_normal_, constant_
from torch.nn.parameter import Parameter


class SineEncoding(nn.Module):
    def __init__(self, k, hidden_dim=128):
        super(SineEncoding, self).__init__()
        self.constant = 100
        self.hidden_dim = hidden_dim
        self.eig_ws = nn.ModuleList([nn.Linear(hidden_dim + 1, 1) for i in range(k)])
        self.k = k

    def forward(self, e):
        # input:  [N]
        # output: [N, k]
        out_e = []
        ee = e.unsqueeze(1)
        for i in range(self.k):
            eeig = torch.full(ee.shape, torch.tensor(1.0)).to(e.device)
            ei = ee.pow(i + 1)
            div = torch.FloatTensor(np.arange(1, int(self.hidden_dim / 2) + 1)).to(e.device)
            pe = ei * div
            eeig = torch.cat((eeig, torch.sin(pe), torch.cos(pe)), dim=1)
            out_e.append(self.eig_ws[i](eeig))
        return out_e


class FeedForwardNetwork(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim):
        super(FeedForwardNetwork, self).__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.gelu(x)
        x = self.layer2(x)
        return x






class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, attention_dropout_rate):
        super(MultiHeadAttention, self).__init__()

        self.num_heads = num_heads

        self.att_size = att_size = hidden_size // num_heads
        self.scale = att_size ** -0.5

        self.linear_q = nn.Linear(hidden_size, num_heads * hidden_size)
        self.linear_k = nn.Linear(hidden_size, num_heads * hidden_size)
        self.linear_v = nn.Linear(hidden_size, num_heads * hidden_size)

        self.att_dropout = nn.Dropout(attention_dropout_rate)

        self.output_layer = nn.Linear(num_heads * hidden_size, hidden_size)

    def forward(self, q, k, v, attn_bias=None):
        orig_q_size = q.size()

        q = self.linear_q(q)  # (183,64)
        k = self.linear_k(k)
        v = self.linear_v(v)

        k = k.transpose(0, 1)  # (64,183)

        x = k.matmul(v)
        if attn_bias is not None:
            x = x + attn_bias
        x = self.att_dropout(x)
        x = torch.matmul(q, x)

        x = self.output_layer(x)

        assert x.size() == orig_q_size
        return x


class DiffMultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, attention_dropout_rate, layer_idx=1):
        super(DiffMultiHeadAttention, self).__init__()

        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_size = hidden_size // num_heads
        self.scale = self.head_size ** -0.5
        #self.lambda_param = nn.Parameter(torch.tensor(lambda_init))

        # 计算λinit
        self.layer_idx = layer_idx
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * (layer_idx - 1))

        # λ的可学习参数，使用与MultiheadDiffAttn相同的初始化方式
        self.lambda_q1 = nn.Parameter(torch.zeros(self.head_size, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.head_size, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.head_size, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.head_size, dtype=torch.float32).normal_(mean=0, std=0.1))

        # 每个头的Q、K、V投影
        #self.q_proj = nn.Linear(hidden_size, 2 * hidden_size)  # 2倍大小用于分割Q1和Q2
        #self.k_proj = nn.Linear(hidden_size, 2 * hidden_size)  # 2倍大小用于分割K1和K2
        #self.v_proj = nn.Linear(hidden_size, hidden_size)

        #self.att_dropout = nn.Dropout(attention_dropout_rate)
        #self.output_layer = nn.Linear(hidden_size, hidden_size)

        # 用于多头注意力的组归一化
        #self.group_norm = nn.GroupNorm(num_heads, hidden_size)
        # 使用RMSNorm替代GroupNorm，如果没有可用的FusedRMSNorm，可以使用LayerNorm
        self.subln = nn.LayerNorm(hidden_size)

        self.att_dropout = nn.Dropout(attention_dropout_rate)

    def forward(self, q, k, v, attn_bias=None):
        bsz, seq_len = q.size(0), q.size(1)
        orig_q_size = q.size()

        # 投影Q、K、V
        q_proj = self.q_proj(q)  # [bsz, seq_len, hidden_size]
        k_proj = self.k_proj(k)  # [bsz, seq_len, hidden_size]
        v_proj = self.v_proj(v)  # [bsz, seq_len, hidden_size//2]

        # 重塑为多头格式
        q = q_proj.view(bsz, seq_len, 2, self.num_heads, self.head_dim)
        k = k_proj.view(bsz, seq_len, 2, self.num_heads, self.head_dim)
        v = v_proj.view(bsz, seq_len, self.num_heads, self.head_dim)

        # 转置以便进行注意力计算
        q = q.permute(0, 2, 3, 1, 4)  # [bsz, 2, num_heads, seq_len, head_dim]
        k = k.permute(0, 2, 3, 1, 4)  # [bsz, 2, num_heads, seq_len, head_dim]
        v = v.permute(0, 2, 1, 3)  # [bsz, num_heads, seq_len, head_dim]
        # 缩放查询
        q = q * self.scaling

        # 计算注意力分数
        attn_weights = torch.matmul(q, k.transpose(-1, -2))  # [bsz, 2, num_heads, seq_len, seq_len]

        # 应用注意力掩码（如果有）
        if attn_bias is not None:
            attn_weights = attn_weights + attn_bias

        # 应用softmax
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).type_as(attn_weights)

        # 计算lambda值
        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
        lambda_full = lambda_1 - lambda_2 + self.lambda_init

        # 差分注意力: attn_weights[:, 0] - lambda_full * attn_weights[:, 1]
        diff_attn = attn_weights[:, 0] - lambda_full * attn_weights[:, 1]  # [bsz, num_heads, seq_len, seq_len]

        # 应用dropout
        diff_attn = self.att_dropout(diff_attn)

        # 与V相乘得到输出
        attn = torch.matmul(diff_attn, v)  # [bsz, num_heads, seq_len, head_dim]

        # 应用子层归一化
        attn = self.subln(attn)

        # 应用(1-λ)缩放
        attn = attn * (1 - self.lambda_init)

        # 重塑回原始维度
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, self.hidden_size)

        # 输出投影
        out = self.output_layer(attn)

        assert out.size() == orig_q_size
        return out

'''
class GrokFormer(nn.Module):

    def __init__(self, nclass, nfeat, nlayer=1, hidden_dim=128, dim=32, nheads=1, k=10,
                 tran_dropout=0.0, feat_dropout=0.0, prop_dropout=0.0, norm='none'):
        super(GrokFormer, self).__init__()

        self.norm = norm
        self.nfeat = nfeat
        self.nlayer = nlayer
        self.nheads = nheads
        self.hidden_dim = hidden_dim
        self.dim = dim

        self.feat_encoder = nn.Sequential(
            nn.Linear(nfeat, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, nclass),
        )


        self.eig_encoder = SineEncoding(k, dim)

        self.mha_dropout = nn.Dropout(tran_dropout)
        self.ffn_dropout = nn.Dropout(tran_dropout)
        self.prop_dropout = nn.Dropout(prop_dropout)

        self.k = k
        self.alpha = nn.Linear(self.k, 1, bias=False)

        self.feat_dp1 = nn.Dropout(feat_dropout)
        self.feat_dp2 = nn.Dropout(feat_dropout)

        if norm == 'none':
            self.mha_norm = nn.LayerNorm(nclass)
            self.ffn_norm = nn.LayerNorm(nclass)
            self.mha = MultiHeadAttention(nclass, nheads, tran_dropout)
            self.ffn = FeedForwardNetwork(nclass, nclass, nclass)
        else:
            self.mha_norm = nn.LayerNorm(hidden_dim)
            self.ffn_norm = nn.LayerNorm(hidden_dim)
            self.mha = MultiHeadAttention(hidden_dim, nheads, tran_dropout)
            self.ffn = FeedForwardNetwork(hidden_dim, hidden_dim, hidden_dim)
            self.classify = nn.Linear(hidden_dim, nclass)

    def transformer_encoder(self, h, h_fur):
        mha_h = self.mha_norm(h)
        mha_h = self.mha(mha_h, mha_h, mha_h)
        mha_h_ = h + self.mha_dropout(mha_h) + h_fur

        ffn_h = self.ffn_norm(mha_h_)
        ffn_h = self.ffn(ffn_h)
        encoder_h = mha_h_ + self.ffn_dropout(ffn_h)
        return encoder_h

    def forward(self, e, u, x):
        N = e.size(0)
        ut = u.permute(1, 0)

        if self.norm == 'none':
            h = self.feat_dp1(x)
            h = self.feat_encoder(h)
            h = self.feat_dp2(h)
        else:
            h = self.feat_dp1(x)
            h = self.linear_encoder(h)

        
        eig = self.eig_encoder(e)  
        new_e = torch.cat(eig, dim=1)
        new_e = self.alpha(new_e)

        for conv in range(self.nlayer):
            utx = ut @ h
            h_encoder = u @ (new_e * utx)
            h_encoder = self.prop_dropout(h_encoder)       
            h = self.transformer_encoder(h, h_encoder)

        if self.norm == 'none':
            return h
        else:
            h = self.feat_dp2(h)
            h = self.classify(h)
            return h
'''


class GrokFormer(nn.Module):

    def __init__(self, nclass, nfeat, nlayer=1, hidden_dim=128, dim=32, nheads=1, k=10,
                 tran_dropout=0.0, feat_dropout=0.0, prop_dropout=0.0, norm='none'):
        super(GrokFormer, self).__init__()

        self.norm = norm
        self.nfeat = nfeat
        self.nlayer = nlayer
        self.nheads = nheads
        self.hidden_dim = hidden_dim
        self.dim = dim

        self.feat_encoder = nn.Sequential(
            nn.Linear(nfeat, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, nclass),
        )

        self.eig_encoder = SineEncoding(k, dim)

        self.mha_dropout = nn.Dropout(tran_dropout)
        self.ffn_dropout = nn.Dropout(tran_dropout)
        self.prop_dropout = nn.Dropout(prop_dropout)

        self.k = k
        self.alpha = nn.Linear(self.k, 1, bias=False)

        self.feat_dp1 = nn.Dropout(feat_dropout)
        self.feat_dp2 = nn.Dropout(feat_dropout)

        # 创建多层注意力模块
        self.attention_layers = nn.ModuleList()
        for l in range(1, nlayer + 1):
            if norm == 'none':
                self.attention_layers.append(DiffMultiHeadAttention(nclass, nheads, tran_dropout, layer_idx=l))
            else:
                self.attention_layers.append(DiffMultiHeadAttention(hidden_dim, nheads, tran_dropout, layer_idx=l))

        if norm == 'none':
            self.mha_norm = nn.LayerNorm(nclass)
            self.ffn_norm = nn.LayerNorm(nclass)
            self.ffn = FeedForwardNetwork(nclass, nclass, nclass)
        else:
            self.mha_norm = nn.LayerNorm(hidden_dim)
            self.ffn_norm = nn.LayerNorm(hidden_dim)
            self.ffn = FeedForwardNetwork(hidden_dim, hidden_dim, hidden_dim)
            self.classify = nn.Linear(hidden_dim, nclass)

    def transformer_encoder(self, h, h_fur, layer_idx):
        mha_h = self.mha_norm(h)
        # 使用对应层的注意力模块
        mha_h = self.attention_layers[layer_idx](mha_h, mha_h, mha_h)
        mha_h_ = h + self.mha_dropout(mha_h) + h_fur

        ffn_h = self.ffn_norm(mha_h_)
        ffn_h = self.ffn(ffn_h)
        encoder_h = mha_h_ + self.ffn_dropout(ffn_h)
        return encoder_h

    def forward(self, e, u, x):
        N = e.size(0)
        ut = u.permute(1, 0)

        if self.norm == 'none':
            h = self.feat_dp1(x)
            h = self.feat_encoder(h)
            h = self.feat_dp2(h)
        else:
            h = self.feat_dp1(x)
            h = self.linear_encoder(h)

        eig = self.eig_encoder(e)
        new_e = torch.cat(eig, dim=1)
        new_e = self.alpha(new_e)

        for conv in range(self.nlayer):
            utx = ut @ h
            h_encoder = u @ (new_e * utx)
            h_encoder = self.prop_dropout(h_encoder)
            h = self.transformer_encoder(h, h_encoder, conv)

        if self.norm == 'none':
            return h
        else:
            h = self.feat_dp2(h)
            h = self.classify(h)
            return h



