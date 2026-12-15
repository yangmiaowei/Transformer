import torch

from model.shared.mask import subsequent_mask


def beam_search_decode(
    model,
    src,
    src_mask,
    max_len,
    start_symbol,
    end_symbol=None,
    beam_size=4,
    length_penalty=1.0,
):
    """Keep the `beam_size` best prefixes and return the best finished one.

    Active prefixes are ranked by the sum of token log-probabilities. Finished
    hypotheses of different lengths are ranked by score / length ** length_penalty.
    A penalty of 0 uses the raw sum, which favors short outputs.
    """
    if beam_size < 1:
        raise ValueError("beam_size must be >= 1")
    if length_penalty < 0:
        raise ValueError("length_penalty must be >= 0")

    memory = model.encode(src, src_mask)
    ys = torch.full((1, 1), start_symbol, dtype=src.dtype, device=src.device)
    scores = torch.zeros(1, device=src.device)
    finished = []

    for _ in range(max_len - 1):
        n = ys.size(0)
        out = model.decode(
            memory.expand(n, -1, -1),
            src_mask.expand(n, -1, -1),
            ys,
            subsequent_mask(ys.size(1)).type_as(src.data),
        )
        log_probs = model.generator(out[:, -1])
        cand_scores = scores.unsqueeze(1) + log_probs
        if end_symbol is not None:
            for beam_i in range(n):
                seq = torch.cat(
                    [ys[beam_i], ys.new_full((1,), end_symbol)],
                    dim=0,
                )
                finished.append((cand_scores[beam_i, end_symbol], seq))
            finished = _trim(finished, beam_size, length_penalty)
            cand_scores = cand_scores.clone()
            cand_scores[:, end_symbol] = float("-inf")

        if not torch.isfinite(cand_scores).any():
            ys = ys[:0]
            break

        vocab_size = cand_scores.size(-1)
        k = min(beam_size, int(torch.isfinite(cand_scores).sum()))
        _, top_idx = torch.topk(cand_scores.view(-1), k)

        next_rows = []
        next_scores = []
        for idx in top_idx.tolist():
            beam_i, token = divmod(idx, vocab_size)
            next_rows.append(torch.cat([ys[beam_i], ys.new_full((1,), token)], dim=0))
            next_scores.append(cand_scores[beam_i, token])
        ys = torch.stack(next_rows, dim=0)
        scores = torch.stack(next_scores)

    for i in range(ys.size(0)):
        finished.append((scores[i], ys[i]))

    finished = _trim(finished, beam_size, length_penalty)
    return finished[0][1].unsqueeze(0)


def _rank(raw, seq, length_penalty):
    raw = float(raw)
    if length_penalty == 0:
        return raw
    generated = max(seq.size(0) - 1, 1)
    return raw / (generated ** length_penalty)


def _trim(finished, beam_size, length_penalty):
    finished.sort(
        key=lambda item: _rank(item[0], item[1], length_penalty),
        reverse=True,
    )
    del finished[beam_size:]
    return finished
