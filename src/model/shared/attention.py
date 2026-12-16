import math

import torch
from torch import nn


def attention(query, key, value, mask=None, dropout=None):
    """Scaled Dot-Product Attention.

    Args:
        query: (B, h, T_q, d_k)
        key:   (B, h, T_k, d_k)
        value: (B, h, T_k, d_v)
        mask:  可广播至 (B, h, T_q, T_k)
               True / 1 表示允许关注
               False / 0 表示屏蔽（填 -inf）
        dropout: Attention weights dropout

    Returns:
        output: (B, h, T_q, d_v)
        attn_weights: (B, h, T_q, T_k)
    """
    # d_k: 每个头的维度
    d_k = query.size(-1)
    # QK^T / sqrt(d_k): (B, h, T_q, d_k) @ (B, h, d_k, T_k) -> (B, h, T_q, T_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # mask == 0 的位置填 -inf，softmax 后为 0
        scores = scores.masked_fill(mask == 0, float("-inf"))
    # Softmax 沿 key 维: (B, h, T_q, T_k)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    # Attn @ V: (B, h, T_q, T_k) @ (B, h, T_k, d_v) -> (B, h, T_q, d_v)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    """Multi-Head Attention.

    要求 d_model % h == 0；每个头维度 d_k = d_v = d_model // h。
    """

    def __init__(self, h, d_model, dropout=0.1):
        """
        Args:
            h: 头数
            d_model: 模型隐藏维度
            dropout: Attention weights dropout 概率
        """
        super().__init__()
        # 隐藏维必须能被头数整除
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        # 4 个线性层: W_q, W_k, W_v, W_o，每个 d_model -> d_model
        self.linears = nn.ModuleList(
            [nn.Linear(d_model, d_model) for _ in range(4)]
        )
        self.attn = None  # 最近一次 forward 的注意力权重，便于可视化
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (B, T_q, d_model)
            key:   (B, T_k, d_model)
            value: (B, T_k, d_model)
            mask:  可广播至 (B, 1, T_q, T_k)；内部会 unsqueeze(1) 以覆盖头维
                   True / 1 允许关注；False / 0 屏蔽

        Returns:
            output: (B, T_q, d_model)
        """
        if mask is not None:
            # 同一 mask 广播到所有头
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) 线性投影并拆成多头
        #    (B, T, d_model) --Linear--> (B, T, d_model)
        #    .view -> (B, T, h, d_k) .transpose(1, 2) -> (B, h, T, d_k)
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) 多头注意力: (B, h, T_q, d_k) -> (B, h, T_q, d_k)
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # 3) 拼接多头再投影回 d_model
        #    transpose: (B, h, T_q, d_k) -> (B, T_q, h, d_k)
        #    contiguous + view: (B, T_q, h * d_k) = (B, T_q, d_model)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        # W_o: (B, T_q, d_model) -> (B, T_q, d_model)
        return self.linears[-1](x)
