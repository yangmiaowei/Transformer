import torch


def build_optimizer(model, config):
    return torch.optim.Adam(
        model.parameters(),
        lr=config["base_lr"],
        betas=(0.9, 0.98),
        eps=1e-9,
    )
