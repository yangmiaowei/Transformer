import copy

from torch import nn

from model.shared.normalization import LayerNorm, SublayerConnection


class Encoder(nn.Module):
    """Encoder：N 层 EncoderLayer 堆叠，最后再做一次 LayerNorm。"""

    def __init__(self, layer, N):
        """
        Args:
            layer: EncoderLayer 模板
            N: 堆叠层数
        """
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        """
        Args:
            x: (B, S, d_model)
            mask: src_mask，可广播至 attention 的 (B, h, S, S)

        Returns:
            output: (B, S, d_model)
        """
        # 依次通过 N 层 EncoderLayer，最后 LayerNorm
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class EncoderLayer(nn.Module):
    """Encoder Layer = Self-Attn + FFN，各包一层 Pre-LN 残差。"""

    def __init__(self, size, self_attn, feed_forward, dropout):
        """
        Args:
            size: d_model
            self_attn: MultiHeadedAttention
            feed_forward: PositionwiseFeedForward
            dropout: SublayerConnection 的 dropout
        """
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        # [0]=attn 残差, [1]=ffn 残差
        self.sublayer = nn.ModuleList(
            [SublayerConnection(size, dropout) for _ in range(2)]
        )
        self.size = size

    def forward(self, x, mask):
        """
        Args:
            x: (B, S, d_model)
            mask: src_mask

        Returns:
            output: (B, S, d_model)
                Self-Attn: Q=K=V=x
        """
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)
