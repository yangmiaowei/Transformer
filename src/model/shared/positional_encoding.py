import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """正弦位置编码：在 token embedding 上按位相加。

    预计算 pe: (1, max_len, d_model)。
    """

    def __init__(self, d_model, dropout, max_len=5000):
        """
        Args:
            d_model: 嵌入维度
            dropout: dropout 概率
            max_len: 预计算位置编码的最大序列长度
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # pe: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        # position: (max_len, 1)
        position = torch.arange(0, max_len).unsqueeze(1)
        # div_term: (d_model/2,)，对应偶数维的频率
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # unsqueeze -> (1, max_len, d_model)，便于与 batch 维广播
        pe = pe.unsqueeze(0)
        # register_buffer: 随模型保存/加载，但不参与梯度更新
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)

        Returns:
            output: (B, T, d_model)
                x + pe[:, :T] 广播相加后再 dropout
        """
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)
