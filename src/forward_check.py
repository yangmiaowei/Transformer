import torch
from datasets import load_dataset

from config import default_config
from data.dataloader import create_dataloader
from data.vocab import load_vocab
from model.build import make_model


def main():
    config = default_config()
    vocab_src, vocab_tgt = load_vocab(config)
    dataset = load_dataset(
        config["dataset"],
        config["lang_pair"],
        split="train[:32]",
    )
    loader = create_dataloader(
        dataset,
        vocab_src,
        vocab_tgt,
        batch_size=4,
        shuffle=True,
    )
    batch = next(iter(loader))
    model = make_model(
        src_vocab=len(vocab_src),
        tgt_vocab=len(vocab_tgt),
        N=config["N"],
        d_model=config["d_model"],
    )
    model.eval()
    with torch.no_grad():
        out = model(
            batch.src,
            batch.tgt,
            batch.src_mask,
            batch.tgt_mask,
        )
        log_probs = model.generator(out)
    print("Decoder output:", out.shape)
    print("Generator output:", log_probs.shape)
    print("预测概率的对数:", log_probs[0, 0])


if __name__ == "__main__":
    main()
