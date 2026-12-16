from torch import nn


class PositionwiseFeedForward(nn.Module):
    """Position-wise FFN: Linear → activation → Dropout → Linear.

    Encoder–Decoder 默认 ReLU；Decoder-only 默认 GELU。
    Dropout 位于 activation 与第二层线性之间（Annotated Transformer 风格）。
    """

    def __init__(self, d_model, d_ff, dropout=0.1, activation="relu"):
        """
        Args:
            d_model: 模型隐藏维度
            d_ff: 中间扩展维度（通常为 4 * d_model）
            dropout: 中间层 dropout 概率
            activation: 'relu' 或 'gelu'
        """
        super().__init__()
        # 两层线性：d_model -> d_ff -> d_model，中间接激活与 dropout
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation!r}")

    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)

        Returns:
            output: (B, T, d_model)
                中间路径 (B, T, d_model) -> (B, T, d_ff) -> (B, T, d_model)
        """
        return self.w_2(self.dropout(self.activation(self.w_1(x))))
