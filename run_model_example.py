import argparse

import torch
from datasets import load_dataset

from data.dataloader import create_dataloader
from data.vocab import load_vocab
from decode import DECODE_METHODS
from inference.examples import show_examples
from config import checkpoint_path, default_config
from model.build import make_model


def run_model_example(
    n_examples=10,
    model_path=None,
    split=None,
    decode_method="greedy",
    beam_size=4,
    length_penalty=1.0,
    temperature=1.0,
    top_k=0,
):
    config = default_config()
    if model_path is None:
        model_path = checkpoint_path(config, "final")
    if split is None:
        split = config["valid_split"]

    print("Loading vocabularies ...")
    vocab_src, vocab_tgt = load_vocab(config)

    print("Preparing data: %s ..." % split)
    dataset = load_dataset(
        config["dataset"],
        config["lang_pair"],
        split=split,
    )
    # batch_size=1 so each printed example is one sentence
    valid_dataloader = create_dataloader(
        dataset,
        vocab_src,
        vocab_tgt,
        batch_size=1,
        shuffle=False,
    )

    print("Loading trained model: %s ..." % model_path)
    model = make_model(
        len(vocab_src),
        len(vocab_tgt),
        N=config["N"],
        d_model=config["d_model"],
    )
    model.load_state_dict(
        torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
    )
    model.eval()

    print("Checking model outputs:")
    example_data = show_examples(
        valid_dataloader,
        model,
        vocab_src,
        vocab_tgt,
        n_examples=n_examples,
        decode_method=decode_method,
        beam_size=beam_size,
        length_penalty=length_penalty,
        temperature=temperature,
        top_k=top_k,
    )
    return model, example_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print translations on the validation split.")
    parser.add_argument("--decode", default="greedy", choices=DECODE_METHODS)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--n-examples", type=int, default=10)
    args = parser.parse_args()
    run_model_example(
        n_examples=args.n_examples,
        decode_method=args.decode,
        beam_size=args.beam_size,
        length_penalty=args.length_penalty,
        temperature=args.temperature,
        top_k=args.top_k,
    )
