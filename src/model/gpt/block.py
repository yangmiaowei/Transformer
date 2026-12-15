from torch import nn

from model.shared.normalization import SublayerConnection


class GPTBlock(nn.Module):
    """Pre-LN GPT block: dual residual sublayers (attn then MLP).

    x1 = x + Attention(LN1(x))
    x2 = x1 + MLP(LN2(x1))

    Uses the same causal self-attention mechanism as the Encoder–Decoder
    decoder's masked self-attn; there is no cross-attention.
    """

    def __init__(self, size, self_attn, feed_forward, dropout):
        super().__init__()
        self.size = size
        self.attn = self_attn
        self.mlp = feed_forward
        self.sublayer = nn.ModuleList(
            [SublayerConnection(size, dropout), SublayerConnection(size, dropout)]
        )

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.attn(x, x, x, mask))
        return self.sublayer[1](x, self.mlp)
