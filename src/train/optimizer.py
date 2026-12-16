"""Optimizer builders for Encoder–Decoder and Decoder-only training."""

import inspect

import torch


def _build_adamw_grouped(model, weight_decay, learning_rate, betas, device_type):
    """AdamW with nanoGPT-style param groups.

    dim >= 2（权重 / embedding）做 weight decay；dim < 2（bias / LayerNorm）不做。
    CUDA 上若可用则使用 fused AdamW。
    """
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = [p for p in param_dict.values() if p.dim() >= 2]
    nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    num_decay = sum(p.numel() for p in decay_params)
    num_nodecay = sum(p.numel() for p in nodecay_params)
    print(
        f"num decayed parameter tensors: {len(decay_params)}, "
        f"with {num_decay:,} parameters"
    )
    print(
        f"num non-decayed parameter tensors: {len(nodecay_params)}, "
        f"with {num_nodecay:,} parameters"
    )

    # CUDA 上若 AdamW 支持 fused 则启用
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == "cuda"
    extra_args = {"fused": True} if use_fused else {}
    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, **extra_args
    )
    print(f"using fused AdamW: {use_fused}")
    return optimizer


def build_optimizer(model, config):
    """Unified optimizer entry.

    - ``arch == "decoder_only"`` 或 ``optimizer == "adamw"`` → 分组 AdamW
    - 否则 → Adam（Encoder–Decoder + Noam 默认）
    """
    kind = config.get("optimizer")
    if kind is None:
        kind = "adamw" if config.get("arch") == "decoder_only" else "adam"

    if kind == "adamw":
        return _build_adamw_grouped(
            model,
            weight_decay=config.get("weight_decay", 0.1),
            learning_rate=config.get("lm_lr", config.get("base_lr", 3e-4)),
            betas=tuple(config.get("betas", (0.9, 0.95))),
            device_type=config.get("device_type", "cpu"),
        )

    return torch.optim.Adam(
        model.parameters(),
        lr=config["base_lr"],
        betas=(0.9, 0.98),
        eps=1e-9,
    )
