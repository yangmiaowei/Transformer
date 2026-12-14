import torch
from torch.utils.data import DataLoader

from data.tokenizer import tokenize_en, tokenize_zh
from data.batch import Batch


def encode(text, tokenizer, vocab, max_len=64):
    tokens = tokenizer(text)
    tokens = tokens[:max_len - 2]

    ids = vocab(tokens)

    return [
        vocab["<s>"],
        *ids,
        vocab["</s>"],
    ]


def collate_fn(samples, vocab_src, vocab_tgt):
    src_ids = [
        encode(
            item["translation"]["en"],
            tokenize_en,
            vocab_src,
        )
        for item in samples
    ]

    tgt_ids = [
        encode(
            item["translation"]["zh"],
            tokenize_zh,
            vocab_tgt,
        )
        for item in samples
    ]

    src_len = max(map(len, src_ids))
    tgt_len = max(map(len, tgt_ids))

    src = torch.full(
        (len(samples), src_len),
        vocab_src["<blank>"],
        dtype=torch.long,
    )

    tgt = torch.full(
        (len(samples), tgt_len),
        vocab_tgt["<blank>"],
        dtype=torch.long,
    )

    for i, ids in enumerate(src_ids):
        src[i, :len(ids)] = torch.tensor(ids)

    for i, ids in enumerate(tgt_ids):
        tgt[i, :len(ids)] = torch.tensor(ids)

    tgt_text = [item["translation"]["zh"] for item in samples]
    return Batch(
        src,
        tgt,
        src_pad=vocab_src["<blank>"],
        tgt_pad=vocab_tgt["<blank>"],
        tgt_text=tgt_text,
    )


def create_dataloader(
    dataset,
    vocab_src,
    vocab_tgt,
    batch_size=16,
    shuffle=False,
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda samples: collate_fn(
            samples,
            vocab_src,
            vocab_tgt,
        ),
    )