from pathlib import Path

import torch
from config import checkpoint_path, default_config
from model.build import make_model
from train.state import TrainState
from train.optimizer import build_optimizer
from train.scheduler import build_scheduler
from train.trainer import run_epoch
from loss.build import build_loss
from data.dataloader import create_dataloader
from datasets import load_dataset


def train_encoder_decoder(vocab_src, vocab_tgt, config=None):
    if config is None:
        config = default_config()
    device = torch.device("cpu")
    config = {**config, "device_type": device.type}
    print(f"Training using device: {device}", flush=True)

    d_model = config["d_model"]
    model = make_model(
        len(vocab_src), len(vocab_tgt), N=config["N"], d_model=d_model
    )
    model.to(device)
    loss_compute = build_loss(model, vocab_tgt, config, device)

    train_dataset = load_dataset(
        config["dataset"],
        config["lang_pair"],
        split=config["train_split"],
    )
    valid_dataset = load_dataset(
        config["dataset"],
        config["lang_pair"],
        split=config["valid_split"],
    )
    print(f"Train size: {len(train_dataset)}, Valid size: {len(valid_dataset)}")

    train_dataloader = create_dataloader(
        train_dataset,
        vocab_src,
        vocab_tgt,
        batch_size=config["batch_size"],
        shuffle=True,
    )
    valid_dataloader = create_dataloader(
        valid_dataset,
        vocab_src,
        vocab_tgt,
        batch_size=config["batch_size"],
        shuffle=False,
    )

    optimizer = build_optimizer(model, config)
    lr_scheduler = build_scheduler(optimizer, config, d_model)
    train_state = TrainState()
    Path(config["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    for epoch in range(config["num_epochs"]):
        model.train()
        print(f"Epoch {epoch} Training ====", flush=True)
        _, train_state = run_epoch(
            train_dataloader,
            model,
            loss_compute,
            optimizer,
            lr_scheduler,
            mode="train+log",
            accum_iter=config["accum_iter"],
            train_state=train_state,
        )

        file_path = checkpoint_path(config, "%.2d" % epoch)
        torch.save(model.state_dict(), file_path)
        print(f"Saved checkpoint: {file_path}", flush=True)

        print(f"Epoch {epoch} Validation ====", flush=True)
        model.eval()
        with torch.no_grad():
            sloss, _ = run_epoch(
                valid_dataloader,
                model,
                loss_compute,
                mode="eval",
            )
        print(f"Validation loss: {sloss:.4f}", flush=True)

    file_path = checkpoint_path(config, "final")
    torch.save(model.state_dict(), file_path)
    print(f"Saved final model: {file_path}", flush=True)
    return model
