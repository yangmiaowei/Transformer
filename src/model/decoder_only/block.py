from torch import nn

from model.shared.normalization import SublayerConnection


class DecoderOnlyBlock(nn.Module):
    """Pre-LN Decoder-only block：因果 Self-Attn → MLP，各包一层残差。

    x1 = x  + Attention(LN1(x))
    x2 = x1 + MLP(LN2(x1))

    与 Encoder–Decoder 的 masked self-attn 相同机制，无 cross-attention。
    """

    def __init__(self, size, self_attn, feed_forward, dropout):
        """
        Args:
            size: d_model
            self_attn: 因果 MultiHeadedAttention
            feed_forward: PositionwiseFeedForward
            dropout: SublayerConnection 的 dropout
        """
        super().__init__()
        self.size = size
        self.attn = self_attn
        self.mlp = feed_forward
        self.sublayer = nn.ModuleList(
            [SublayerConnection(size, dropout), SublayerConnection(size, dropout)]
        )

    def forward(self, x, mask):
        """
        Args:
            x: (B, T, d_model)
            mask: (1, T, T) 因果 mask（内部会再扩到头维）

        Returns:
            output: (B, T, d_model)
                Self-Attn: Q=K=V=x
        """
        x = self.sublayer[0](x, lambda x: self.attn(x, x, x, mask))
        return self.sublayer[1](x, self.mlp)
