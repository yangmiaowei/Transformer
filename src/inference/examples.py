from decode import decode


def ids_to_text(ids, vocab, pad_idx, join_with=""):
    itos = vocab.get_itos()
    tokens = []
    for x in ids:
        x = int(x)
        if x == pad_idx:
            continue
        tok = itos[x]
        if tok == "<s>":
            continue
        if tok in ("</s>", "<blank>"):
            break
        tokens.append(tok)
    return join_with.join(tokens)


def show_examples(
    valid_dataloader,
    model,
    vocab_src,
    vocab_tgt,
    n_examples=15,
    max_len=64,
    decode_method="greedy",
    beam_size=4,
    length_penalty=1.0,
    temperature=1.0,
    top_k=0,
):
    src_pad_idx = vocab_src["<blank>"]
    tgt_pad_idx = vocab_tgt["<blank>"]
    sos_idx = vocab_tgt["<s>"]
    eos_idx = vocab_tgt["</s>"]
    results = []

    print("Decode method: %s" % decode_method)
    data_iter = iter(valid_dataloader)
    for idx in range(n_examples):
        try:
            batch = next(data_iter)
        except StopIteration:
            break

        src = batch.src[0:1]
        src_mask = batch.src_mask[0:1]

        print("\nExample %d ========\n" % idx)

        src_text = ids_to_text(src[0], vocab_src, src_pad_idx, join_with=" ")
        tgt_text = batch.tgt_text[0]

        model_out = decode(
            decode_method,
            model,
            src,
            src_mask,
            max_len,
            sos_idx,
            end_symbol=eos_idx,
            beam_size=beam_size,
            length_penalty=length_penalty,
            temperature=temperature,
            top_k=top_k,
        )[0]
        model_text = ids_to_text(model_out, vocab_tgt, tgt_pad_idx, join_with="")

        print("Source Text (Input)        : " + src_text.replace("\n", ""))
        print("Target Text (Ground Truth) : " + tgt_text.replace("\n", ""))
        print("Model Output               : " + model_text.replace("\n", ""))

        results.append((src_text, tgt_text, model_text))

    return results
