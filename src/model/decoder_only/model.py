import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.shared.mask import subsequent_mask
from model.shared.normalization import LayerNorm


class DecoderOnly(nn.Module):
    """Decoder-only 语言模型（GPT-2 / nanoGPT 风格）。

    数据流：
      idx (B, T)
        --wte--> (B, T, d_model) + wpe(pos) (T, d_model)
        --drop / N × DecoderOnlyBlock / ln_f--> (B, T, d_model)
        --lm_head--> logits
    """

    def __init__(
        self,
        block,
        n_layer,
        vocab_size,
        d_model,
        block_size,
        dropout=0.1,
        weight_tying=True,
    ):
        """
        Args:
            block: DecoderOnlyBlock 模板
            n_layer: Transformer block 层数
            vocab_size: 词表大小
            d_model: 隐藏维度
            block_size: 最大序列长度
            dropout: embedding dropout
            weight_tying: 是否共享 wte 与 lm_head 权重
        """
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.d_model = d_model

        # wte: (vocab_size, d_model)；wpe: (block_size, d_model)
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(n_layer)])
        self.ln_f = LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if weight_tying:
            self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # 残差出口投影按深度缩放
        for pn, p in self.named_parameters():
            if pn.endswith("w_2.weight") or pn.endswith("linears.3.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer)
                )

        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        """参数量；non_embedding=True 时减去位置 embedding（wpe）。

        token embedding（wte）在 weight tying 下同时作为 lm_head 权重，故仍计入。
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        # Linear / Embedding 权重 ~ N(0, 0.02)；bias 置 0
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        Args:
            idx: (B, T) token ids
            targets: (B, T) 可选；给定时计算交叉熵 loss

        Returns:
            logits: 训练时 (B, T, vocab)；推理时 (B, 1, vocab)
            loss: 标量，或 None（推理）
        """
        device = idx.device
        _b, t = idx.size()
        if t > self.block_size:
            raise ValueError(
                f"Sequence length {t} exceeds block_size {self.block_size}"
            )

        # pos: (T,)；wte: (B, T, d_model)；wpe: (T, d_model) -> 广播相加
        pos = torch.arange(0, t, dtype=torch.long, device=device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        # mask: (1, T, T)
        mask = subsequent_mask(t).to(device)
        for block in self.blocks:
            x = block(x, mask)  # (B, T, d_model)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)  # (B, T, vocab)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),  # (B*T, vocab)
                targets.view(-1),                  # (B*T,)
                ignore_index=-1,
            )
        else:
            # 只取最后一步，保留时间维
            logits = self.lm_head(x[:, [-1], :])  # (B, 1, vocab)
            loss = None
        return logits, loss
