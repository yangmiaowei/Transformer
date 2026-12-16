import copy

from model.decoder_only.block import DecoderOnlyBlock
from model.decoder_only.model import DecoderOnly
from model.shared.attention import MultiHeadedAttention
from model.shared.feed_forward import PositionwiseFeedForward


def make_decoder_only_model(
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
    """用共享算子搭建 Decoder-only 语言模型。"""
    c = copy.deepcopy
    attn = MultiHeadedAttention(n_head, d_model, dropout=dropout)
    ff = PositionwiseFeedForward(
        d_model, d_ff, dropout=dropout, activation=activation
    )
    # 因果 Self-Attn + FFN；N 层由 DecoderOnly 内部 deepcopy
    block = DecoderOnlyBlock(d_model, c(attn), c(ff), dropout)
    return DecoderOnly(
        block=block,
        n_layer=n_layer,
        vocab_size=vocab_size,
        d_model=d_model,
        block_size=block_size,
        dropout=dropout,
        weight_tying=weight_tying,
    )
