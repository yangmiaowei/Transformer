"""Entry point: python src/train.py"""

from config import default_config
from data.vocab import load_vocab
from train.train_model import train_model


if __name__ == "__main__":
    config = default_config()
    vocab_src, vocab_tgt = load_vocab(config)
    train_model(vocab_src, vocab_tgt, config)
