
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, L, _ = x.shape

        # 1. Linear projections
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. Split heads
        Q = Q.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        # [B, H, L, d_k]

        # 3. Scaled Dot-Product Attention
        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)

        out = torch.matmul(attn, V)
        # [B, H, L, d_k]

        # 4. Concatenate heads
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, L, self.d_model)

        # 5. Output projection
        out = self.W_o(out)

        return out


mha = MultiHeadAttention(d_model=512, num_heads=8)

x = torch.randn(2, 10, 512)
y = mha(x)

print(y.shape)
# torch.Size([2, 10, 512])


# 真正需要理解的几个细节
# ① 为什么 Linear 的输出维度还是 d_model？

# 因为我们一次性计算所有 Head 的 Q、K、V：
# \[
# W_Q\in\mathbb{R}^{d_{model}\times d_{model}}
# \]

# 随后再拆成 H 个子空间。

# ② 为什么 transpose(1, 2)？

# 将：
# \[
# (B,L,H,d_k)
# \]

# 变成：
# \[
# (B,H,L,d_k)
# \]

# 让每个 Head 拥有独立的序列维度，方便批量矩阵乘法。

# ③ 为什么 K.transpose(-2,-1)？

# K 原本是：
# \[
# (B,H,L,d_k)
# \]

# 转置最后两个维度：
# \[
# (B,H,d_k,L)
# \]

# 因此：
# \[
# QK^T:(B,H,L,L)
# \]

# 得到每个 Head 内所有 Query 对所有 Key 的注意力分数。

# ④ 为什么 contiguous()？

# transpose 通常只改变 Tensor 的 stride，不保证内存连续。

# contiguous() 让后面的 view 可以安全地按照目标形状解释内存布局。