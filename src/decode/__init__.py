import torch

from decode.beam_search import beam_search_decode
from decode.greedy import greedy_decode
from decode.sampling import sample_decode


DECODE_METHODS = ("greedy", "beam", "sample")


def decode(
    method,
    model,
    src,
    src_mask,
    max_len,
    start_symbol,
    end_symbol=None,
    beam_size=4,
    length_penalty=1.0,
    temperature=1.0,
    top_k=0,
):
    """Decode one sentence. `method` is greedy, beam, or sample."""
    if method not in DECODE_METHODS:
        names = ", ".join(DECODE_METHODS)
        raise ValueError(f"Unknown decode method {method!r}. Choose from: {names}")
    if src.size(0) != 1:
        raise ValueError("decode expects one sentence (batch size 1)")

    with torch.no_grad():
        if method == "greedy":
            return greedy_decode(
                model, src, src_mask, max_len, start_symbol, end_symbol=end_symbol
            )
        if method == "beam":
            return beam_search_decode(
                model,
                src,
                src_mask,
                max_len,
                start_symbol,
                end_symbol=end_symbol,
                beam_size=beam_size,
                length_penalty=length_penalty,
            )
        return sample_decode(
            model,
            src,
            src_mask,
            max_len,
            start_symbol,
            end_symbol=end_symbol,
            temperature=temperature,
            top_k=top_k,
        )
