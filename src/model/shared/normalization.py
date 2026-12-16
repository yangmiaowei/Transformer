import torch
from torch import nn


class LayerNorm(nn.Module):
    """LayerNorm：在最后一维（特征维）上做归一化。"""

    def __init__(self, features, eps=1e-6):
        """
        Args:
            features: 特征维大小（通常为 d_model）
            eps: 数值稳定项
        """
        super().__init__()
        # weight / bias: (features,)
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        """
        Args:
            x: (..., features)，常见为 (B, T, d_model)

        Returns:
            output: 与 x 同形
                mean/var 沿最后一维，形状 (..., 1)
        """
        mean = x.mean(-1, keepdim=True)
        # unbiased=False：除以 n，与 F.layer_norm / nn.LayerNorm 一致
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


class SublayerConnection(nn.Module):
    """残差连接 + Dropout（Pre-LN）：x + Dropout(Sublayer(LN(x)))。"""

    def __init__(self, size, dropout):
        """
        Args:
            size: 特征维大小（通常为 d_model）
            dropout: 残差支路上的 dropout 概率
        """
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        """
        Args:
            x: (B, T, size)
            sublayer: 可调用对象，输入/输出均为 (B, T, size)

        Returns:
            output: (B, T, size)
        """
        return x + self.dropout(sublayer(self.norm(x)))
