import torch


def subsequent_mask(size):
    """因果（subsequent）mask，用于自回归 self-attention。

    Args:
        size: 序列长度 T

    Returns:
        mask: (1, T, T)
            下三角（含对角线）为 True / 1（允许关注）
            上三角为 False / 0（屏蔽）
            MultiHeadedAttention 内会再 unsqueeze(1)
            变为 (1, 1, T, T)，广播到 (B, h, T, T)
    """
    attn_shape = (1, size, size)
    # 上三角（不含对角）置 1，再取反得到下三角 mask
    mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return mask == 0
