import torch


def subsequent_mask(size):
    """Causal (subsequent) mask for autoregressive self-attention.

    Convention for this repo's hand-written attention:
    - 0 = masked (blocked)
    - nonzero = allowed
    Shape: (1, size, size), lower-triangular True/1 on and below diagonal.
    """
    attn_shape = (1, size, size)
    mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return mask == 0
