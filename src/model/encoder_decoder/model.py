from torch import nn

from model.shared.embedding import Embeddings


class EncoderDecoder(nn.Module):
    """标准 Encoder–Decoder Transformer。

    数据流（S=源长，T=目标长）：
      src (B, S) --src_embed--> (B, S, d_model) --Encoder--> memory (B, S, d_model)
      tgt (B, T) --tgt_embed--> (B, T, d_model) --Decoder--> (B, T, d_model)
    词表投影由 Generator 在训练/推理时另行调用。
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        """
        Args:
            encoder: Encoder
            decoder: Decoder
            src_embed: 源端 Embedding + PositionalEncoding
            tgt_embed: 目标端 Embedding + PositionalEncoding
            generator: Generator（d_model -> vocab log-probs）
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        """参数量；non_embedding=True 时减去 token Embedding 权重。

        正弦位置编码为 buffer，不计入 parameters。
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            for module in self.modules():
                if isinstance(module, Embeddings):
                    n_params -= module.lut.weight.numel()
        return n_params

    def forward(self, src, tgt, src_mask, tgt_mask):
        """
        Args:
            src: (B, S)
            tgt: (B, T)
            src_mask: 源端 mask
            tgt_mask: 目标端 mask

        Returns:
            output: (B, T, d_model) decoder 隐状态（不含 generator）
        """
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        """
        Args:
            src: (B, S)
            src_mask: 源端 mask

        Returns:
            memory: (B, S, d_model)
        """
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        """
        Args:
            memory: (B, S, d_model)
            src_mask: 源端 mask
            tgt: (B, T)
            tgt_mask: 目标端 mask

        Returns:
            output: (B, T, d_model)
        """
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)
