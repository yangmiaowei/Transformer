import math

from torch import nn


class Embeddings(nn.Module):
    """Token Embedding：将 token id 映射为 d_model 维向量，并按论文缩放。"""

    def __init__(self, d_model, vocab):
        """
        Args:
            d_model: 嵌入维度
            vocab: 词表大小
        """
        super().__init__()
        # lut: (vocab_size, d_model)
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        """
        Args:
            x: (B, T) token ids

        Returns:
            output: (B, T, d_model)，已乘以 sqrt(d_model)
        """
        return self.lut(x) * math.sqrt(self.d_model)
