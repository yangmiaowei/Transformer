import copy

from torch import nn

from model.encoder_decoder.decoder import Decoder, DecoderLayer
from model.encoder_decoder.encoder import Encoder, EncoderLayer
from model.encoder_decoder.encoder_decoder import EncoderDecoder
from model.encoder_decoder.generator import Generator
from model.shared.attention import MultiHeadedAttention
from model.shared.embedding import Embeddings
from model.shared.feed_forward import PositionwiseFeedForward
from model.shared.positional_encoding import PositionalEncoding


def make_encoder_decoder_model(
    src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1
):
    """Construct an Encoder–Decoder Transformer (Pre-LN, Annotated style)."""
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab),
    )

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
