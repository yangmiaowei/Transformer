import math

import torch
from torch import nn
from torch.nn import functional as F

from model.shared.mask import subsequent_mask
from model.shared.normalization import LayerNorm
from model.shared.utils import clones


class GPT(nn.Module):
    """Decoder-only language model (GPT-2 / nanoGPT style layout).

    Token + learned position embeddings → N × GPTBlock → final LN → lm_head.
    Optional weight tying between wte and lm_head.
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
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = clones(block, n_layer)
        self.ln_f = LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if weight_tying:
            self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("w_2.weight") or pn.endswith("linears.3.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer)
                )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        _b, t = idx.size()
        if t > self.block_size:
            raise ValueError(
                f"Sequence length {t} exceeds block_size {self.block_size}"
            )

        pos = torch.arange(0, t, dtype=torch.long, device=device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        mask = subsequent_mask(t).to(device)
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss
