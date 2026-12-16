"""Entry point: python src/train_encoder_decoder.py"""

from config import default_config
from data.vocab import load_vocab
from train.encoder_decoder import train_encoder_decoder


if __name__ == "__main__":
    config = default_config()
    vocab_src, vocab_tgt = load_vocab(config)
    train_encoder_decoder(vocab_src, vocab_tgt, config)
