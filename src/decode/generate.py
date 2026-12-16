import torch
from torch.nn import functional as F


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """自回归采样（Decoder-only LM，nanoGPT 风格）。

    Args:
        idx: (B, T) 已有 token 序列
        max_new_tokens: 最多新生成的 token 数
        temperature: 温度系数，越大输出越多样
        top_k: 若给定，仅在概率最高的 k 个 token 中采样
    """
    model.eval()
    for _ in range(max_new_tokens):
        # 序列过长时截断到 block_size
        idx_cond = (
            idx
            if idx.size(1) <= model.block_size
            else idx[:, -model.block_size :]
        )
        # 前向得到 logits: (B, T, vocab) 或推理时 (B, 1, vocab)
        logits, _ = model(idx_cond)
        # 取最后一步，除以温度控制多样性
        logits = logits[:, -1, :] / temperature
        # Top-K：非 top_k 位置置 -inf，softmax 后概率为 0
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(logits, dim=-1)
        # 按概率采样下一个 token，拼到序列末尾作为下一步输入
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
