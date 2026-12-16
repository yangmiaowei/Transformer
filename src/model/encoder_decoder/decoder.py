import copy

from torch import nn

from model.shared.normalization import LayerNorm, SublayerConnection


class Decoder(nn.Module):
    """Decoder：N 层 DecoderLayer 堆叠，最后再做一次 LayerNorm。"""

    def __init__(self, layer, N):
        """
        Args:
            layer: DecoderLayer 模板
            N: 堆叠层数
        """
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        """
        Args:
            x: (B, T, d_model) 目标序列嵌入
            memory: (B, S, d_model) Encoder 输出
            src_mask: 源端 mask，用于 cross-attn
            tgt_mask: 目标端因果/pad mask，用于 self-attn

        Returns:
            output: (B, T, d_model)
        """
        # 依次通过 N 层 DecoderLayer，最后 LayerNorm
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    """Decoder Layer = Masked Self-Attn + Cross-Attn + FFN。"""

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        """
        Args:
            size: d_model
            self_attn: 因果 MultiHeadedAttention
            src_attn: cross-attn MultiHeadedAttention
            feed_forward: PositionwiseFeedForward
            dropout: SublayerConnection 的 dropout
        """
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        # masked self-attn / cross-attn / ffn
        self.sublayer = nn.ModuleList(
            [SublayerConnection(size, dropout) for _ in range(3)]
        )

    def forward(self, x, memory, src_mask, tgt_mask):
        """
        Args:
            x: (B, T, d_model)
            memory: (B, S, d_model)
            src_mask: 源端 mask
            tgt_mask: 目标端因果 mask

        Returns:
            output: (B, T, d_model)
                1) Masked Self-Attn: Q=K=V=x
                2) Cross-Attn: Q=x, K=V=memory
                3) FFN
        """
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)
