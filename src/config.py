from pathlib import Path


def default_config():
    return {
        "arch": "encoder_decoder",
        "batch_size": 16,
        "num_epochs": 5,
        "accum_iter": 1,
        "base_lr": 1.0,
        "warmup": 400,
        "loss": "label_smoothing",
        "smoothing": 0.1,
        "N": 2,
        "d_model": 512,
        "dataset": "Helsinki-NLP/opus-100",
        "lang_pair": "en-zh",
        "train_split": "train[:2000]",
        "valid_split": "validation[:200]",
        "vocab_path": "opus100_en_zh_vocab.pt",
        "checkpoint_dir": "checkpoints",
        "file_prefix": "opus100_en_zh_",
    }


def checkpoint_path(config, suffix):
    return Path(config["checkpoint_dir"]) / ("%s%s.pt" % (config["file_prefix"], suffix))
