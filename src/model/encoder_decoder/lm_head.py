from torch import nn
from torch.nn.functional import log_softmax


class LMHead(nn.Module):
    """最终线性投影 + log_softmax，将隐状态映射到词表 log 概率。

    对应 Decoder-only 的 ``lm_head``；本实现额外做 log_softmax（配合 KL / CE）。
    """

    def __init__(self, d_model, vocab):
        """
        Args:
            d_model: 模型隐藏维度
            vocab: 目标词表大小
        """
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)

        Returns:
            log_probs: (B, T, vocab)
        """
        return log_softmax(self.proj(x), dim=-1)
