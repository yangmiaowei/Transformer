from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.lm.char_dataset import CharLMDataset, build_char_vocab, load_text
from decode.generate import generate
from model.gpt.build import make_gpt_model


def default_lm_config():
    root = Path(__file__).resolve().parents[2]
    return {
        "arch": "gpt",
        "lm_text_path": str(root / "src" / "data" / "lm" / "input.txt"),
        "block_size": 64,
        "n_layer": 2,
        "d_model": 128,
        "d_ff": 512,
        "n_head": 4,
        "dropout": 0.1,
        "activation": "gelu",
        "weight_tying": True,
        "lm_batch_size": 32,
        "lm_lr": 3e-4,
        "lm_max_steps": 200,
        "lm_log_interval": 20,
        "lm_sample_tokens": 80,
        "checkpoint_dir": "checkpoints",
        "lm_checkpoint": "gpt_char_final.pt",
    }


def train_lm(config=None):
    if config is None:
        config = default_lm_config()

    device = torch.device("cpu")
    text = load_text(config["lm_text_path"])
    stoi, itos = build_char_vocab(text)
    dataset = CharLMDataset(text, stoi, config["block_size"])
    loader = DataLoader(
        dataset,
        batch_size=config["lm_batch_size"],
        shuffle=True,
        drop_last=True,
    )

    model = make_gpt_model(
        vocab_size=len(stoi),
        n_layer=config["n_layer"],
        d_model=config["d_model"],
        d_ff=config["d_ff"],
        n_head=config["n_head"],
        block_size=config["block_size"],
        dropout=config["dropout"],
        activation=config["activation"],
        weight_tying=config["weight_tying"],
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lm_lr"])

    print(
        f"LM chars={len(text)} vocab={len(stoi)} "
        f"windows={len(dataset)} device={device}",
        flush=True,
    )

    model.train()
    data_iter = iter(loader)
    for step in range(1, config["lm_max_steps"] + 1):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)
        x, y = x.to(device), y.to(device)
        _logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % config["lm_log_interval"] == 0 or step == 1:
            print(f"step {step:4d} | loss {loss.item():.4f}", flush=True)

    Path(config["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    ckpt = Path(config["checkpoint_dir"]) / config["lm_checkpoint"]
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "stoi": stoi,
            "itos": itos,
        },
        ckpt,
    )
    print(f"Saved checkpoint: {ckpt}", flush=True)

    prompt = "To be, or not to be"
    idx = torch.tensor(
        [[stoi[c] for c in prompt if c in stoi]], dtype=torch.long, device=device
    )
    out = generate(model, idx, max_new_tokens=config["lm_sample_tokens"], temperature=0.8, top_k=20)
    sample = "".join(itos[int(i)] for i in out[0].tolist())
    print("--- sample ---", flush=True)
    print(sample, flush=True)
    return model, stoi, itos
