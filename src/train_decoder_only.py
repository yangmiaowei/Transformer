"""Entry point: python src/train_decoder_only.py"""

from train.decoder_only import default_decoder_only_config, train_decoder_only


if __name__ == "__main__":
    train_decoder_only(default_decoder_only_config())
