import copy

from model.gpt.block import GPTBlock
from model.gpt.model import GPT
from model.shared.attention import MultiHeadedAttention
from model.shared.feed_forward import PositionwiseFeedForward


def make_gpt_model(
    vocab_size,
    n_layer=2,
    d_model=128,
    d_ff=512,
    n_head=4,
    block_size=128,
    dropout=0.1,
    activation="gelu",
    weight_tying=True,
):
    """Build a small GPT-style Decoder-only LM from shared operators."""
    c = copy.deepcopy
    attn = MultiHeadedAttention(n_head, d_model, dropout=dropout)
    ff = PositionwiseFeedForward(
        d_model, d_ff, dropout=dropout, activation=activation
    )
    block = GPTBlock(d_model, c(attn), c(ff), dropout)
    return GPT(
        block=block,
        n_layer=n_layer,
        vocab_size=vocab_size,
        d_model=d_model,
        block_size=block_size,
        dropout=dropout,
        weight_tying=weight_tying,
    )
