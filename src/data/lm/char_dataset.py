from pathlib import Path

import torch
from torch.utils.data import Dataset


def load_text(path):
    return Path(path).read_text(encoding="utf-8")


def build_char_vocab(text):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


class CharLMDataset(Dataset):
    """Character-level LM windows with equal-length shifted labels.

    For each index i:
      x = tokens[i : i + block_size]
      y = tokens[i + 1 : i + 1 + block_size]
    so shape(x) == shape(y) and position t predicts token t+1.
    """

    def __init__(self, text, stoi, block_size):
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        if len(data) < block_size + 1:
            raise ValueError(
                f"Text length {len(data)} is shorter than block_size+1 "
                f"({block_size + 1})"
            )
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
