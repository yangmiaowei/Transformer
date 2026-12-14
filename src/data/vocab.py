from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset

from config import default_config
from data.tokenizer import tokenize_en, tokenize_zh


class Vocab:
    def __init__(self, itos, default_index=None):
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.default_index = default_index

    def __len__(self):
        return len(self.itos)

    def __getitem__(self, token):
        if token in self.stoi:
            return self.stoi[token]
        if self.default_index is not None:
            return self.default_index
        raise KeyError(token)

    def __call__(self, tokens):
        if isinstance(tokens, (str, bytes)):
            return self[tokens]
        return [self[tok] for tok in tokens]

    def set_default_index(self, index):
        self.default_index = index

    def get_itos(self):
        return self.itos

    def get_stoi(self):
        return self.stoi


def build_vocab_from_iterator(
    iterator,
    min_freq=1,
    specials=None,
):
    specials = list(specials or [])
    counter = Counter()

    for tokens in iterator:
        counter.update(tokens)

    itos = list(specials)

    for tok, freq in sorted(
        counter.items(),
        key=lambda kv: (-kv[1], kv[0]),
    ):
        if freq >= min_freq and tok not in itos:
            itos.append(tok)

    return Vocab(itos)


def build_vocabulary(train_dataset):
    specials = ["<s>", "</s>", "<blank>", "<unk>"]

    def yield_src_tokens():
        for item in train_dataset:
            text = item["translation"]["en"]
            yield tokenize_en(text)

    def yield_tgt_tokens():
        for item in train_dataset:
            text = item["translation"]["zh"]
            yield tokenize_zh(text)

    print("Building English Vocabulary ...")
    vocab_src = build_vocab_from_iterator(
        yield_src_tokens(),
        min_freq=1,
        specials=specials,
    )

    print("Building Chinese Vocabulary ...")
    vocab_tgt = build_vocab_from_iterator(
        yield_tgt_tokens(),
        min_freq=1,
        specials=specials,
    )

    vocab_src.set_default_index(vocab_src["<unk>"])
    vocab_tgt.set_default_index(vocab_tgt["<unk>"])

    return vocab_src, vocab_tgt


def load_vocab(config=None):
    if config is None:
        config = default_config()
    vocab_path = Path(config["vocab_path"])

    if not vocab_path.exists():
        train_dataset = load_dataset(
            config["dataset"],
            config["lang_pair"],
            split=config["train_split"],
        )

        vocab_src, vocab_tgt = build_vocabulary(train_dataset)

        torch.save((vocab_src, vocab_tgt), vocab_path)
    else:
        vocab_src, vocab_tgt = torch.load(
            vocab_path,
            map_location="cpu",
            weights_only=False,
        )

    print("Finished.\nVocabulary sizes:")
    print("English:", len(vocab_src))
    print("Chinese:", len(vocab_tgt))

    return vocab_src, vocab_tgt