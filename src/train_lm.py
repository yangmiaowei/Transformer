"""Entry point: python src/train_lm.py"""

from train.train_lm import default_lm_config, train_lm


if __name__ == "__main__":
    train_lm(default_lm_config())
