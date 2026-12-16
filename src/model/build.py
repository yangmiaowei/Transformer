from model.encoder_decoder.build import make_encoder_decoder_model


def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    """Backward-compatible alias for the Encoder–Decoder builder."""
    return make_encoder_decoder_model(
        src_vocab, tgt_vocab, N=N, d_model=d_model, d_ff=d_ff, h=h, dropout=dropout
    )


def make_model_by_arch(arch, **kwargs):
    """Unified entry: arch in {'encoder_decoder', 'decoder_only'}."""
    if arch == "encoder_decoder":
        return make_encoder_decoder_model(**kwargs)
    if arch == "decoder_only":
        from model.decoder_only.build import make_decoder_only_model

        return make_decoder_only_model(**kwargs)
    raise ValueError(f"Unknown arch: {arch!r}")
