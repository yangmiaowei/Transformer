import copy

from torch import nn

from model.encoder_decoder.decoder import Decoder, DecoderLayer
from model.encoder_decoder.encoder import Encoder, EncoderLayer
from model.encoder_decoder.model import EncoderDecoder
from model.encoder_decoder.lm_head import LMHead
from model.shared.attention import MultiHeadedAttention
from model.shared.embedding import Embeddings
from model.shared.feed_forward import PositionwiseFeedForward
from model.shared.positional_encoding import PositionalEncoding


def make_encoder_decoder_model(
    src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1
):
    """构建 Encoder–Decoder Transformer（Pre-LN，Annotated Transformer 风格）。"""
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    # DecoderLayer 内：masked self-attn + cross-attn + FFN（后两者各 deepcopy 一份）
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        LMHead(d_model, tgt_vocab),
    )

    # 权重 Xavier 初始化（偏置等 1 维参数跳过）
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
