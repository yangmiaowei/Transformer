import torch

from model.shared.mask import subsequent_mask


def sample_decode(
    model,
    src,
    src_mask,
    max_len,
    start_symbol,
    end_symbol=None,
    temperature=1.0,
    top_k=0,
):
    """Draw the next token from the model distribution.

    `temperature` flattens the distribution as it rises. `top_k` keeps only the
    k most likely tokens before sampling; 0 keeps the full vocabulary.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")

    memory = model.encode(src, src_mask)
    ys = torch.full((1, 1), start_symbol, dtype=src.dtype, device=src.device)
    for _ in range(max_len - 1):
        out = model.decode(
            memory,
            src_mask,
            ys,
            subsequent_mask(ys.size(1)).type_as(src.data),
        )
        log_prob = model.generator(out[:, -1]).squeeze(0)
        log_prob = log_prob / temperature
        if top_k:
            k = min(top_k, log_prob.size(0))
            values, indices = torch.topk(log_prob, k)
            filtered = log_prob.new_full(log_prob.shape, float("-inf"))
            filtered.scatter_(0, indices, values)
            log_prob = filtered
        next_word = torch.multinomial(torch.softmax(log_prob, dim=-1), num_samples=1)
        ys = torch.cat([ys, next_word.view(1, 1).type_as(src.data)], dim=1)
        if end_symbol is not None and int(next_word) == end_symbol:
            break
    return ys
