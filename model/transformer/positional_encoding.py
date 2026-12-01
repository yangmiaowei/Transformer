import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    "Implement the PE function."

    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)  # 向模块注册一个“持久的张量（tensor）”，但它不是可训练参数。
        # 把 tensor 绑定到模块的属性名 "pe"，以后可以通过 self.pe 访问。
        # “这是模型的一部分，要跟着模型一起保存/加载（save/load state_dict）”
        # “但这个 tensor 不是需要优化的参数，不参与梯度更新。”
        # self.param = nn.Parameter(tensor) 注册后是否参与反向传播（是） 是否出现在 state_dict（是） 作用场景（可训练参数（如权重））
        # self.register_buffer("bias", tensor) 注册后是否参与反向传播（否） 是否出现在 state_dict（是） 作用场景（常量缓存（如mask、统计量））

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)
