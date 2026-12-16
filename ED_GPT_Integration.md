# Encoder–Decoder × Decoder-only 整合方案

本文档是 `feature/ed-gpt-integration` 分支的实施依据。目标：在同一仓库内对照实现两种架构，用共享算子理解「哪些相同、哪些只是组装不同」。

## 1. 目标与边界

### 要完成的

1. **Encoder–Decoder**：保留现有英译中链路（OPUS-100），作为完整 Transformer 教学实现。
2. **Decoder-only**：独立模型与训练入口，做 next-token 语言模型（GPT-2 / nanoGPT 风格）。
3. **Shared**：共享底层算子的**代码与接口**（不是共享参数实例）。

### 刻意不做

- 不把 TinyTransformer 收成第三种正式架构（`refs/` 仅作对照）。
- 不上 KV Cache / PagedAttention（另有 Inference 笔记，模型跑通后再接）。
- Phase B 不新建厚的 `causal_self_attention.py`；初期直接 `attn(x, x, x, mask=causal_mask)`。
- 不为「将来接 SDPA」提前大改现有手写 attention。
- 不同时实现 Post-LN 双路径；代码保持现有 Pre-LN，文档说明与 2017 原文差异。

## 2. 架构关系（教学口径）

| 位置 | Attention | Mask |
|------|-----------|------|
| Encoder | Bidirectional Self-Attention | Padding |
| ED Decoder masked self-attn | Causal Self-Attention | Causal ∧ Padding |
| ED Decoder cross-attn | Cross-Attention | Src Padding |
| Decoder-only | Causal Self-Attention | Causal（定长 LM 可暂无 padding） |

**准确表述**：Decoder-only 与 Encoder–Decoder 的 Decoder **共享因果自注意力机制**；Decoder-only **移除 Encoder 与 Cross-Attention**，整模组织为自回归语言模型。

不要简化成「只是 mask 变严」。

### Pre-LN vs Post-LN

当前 `SublayerConnection` 为 **Pre-LN**：

\[
x + \operatorname{Sublayer}(\operatorname{LN}(x))
\]

Vaswani et al. 2017 原文为 **Post-LN**：

\[
\operatorname{LN}(x + \operatorname{Sublayer}(x))
\]

因此 `encoder_decoder/` **不得**标注为「论文原式」，应称为 **Encoder–Decoder Transformer（本仓库实现为 Pre-LN）**。Annotated Transformer 为代码简便采用了 Pre-LN；GPT-2 / nanoGPT 亦为 Pre-LN。

DecoderOnlyBlock 必须是完整双残差（禁止 Tiny 那种先 `x = ln(x)` 再残差接到 LN 输出上的写法）：

\[
x_1 = x + \operatorname{Attention}(\operatorname{LN}_1(x))
\]

\[
x_2 = x_1 + \operatorname{MLP}(\operatorname{LN}_2(x_1))
\]

### Shared 语义

- **共享**：实现、接口、数学定义。
- **不共享**：默认各自 `Embedding(...)` / `Linear(...)` 参数实例。
- 例外：Decoder-only 可选 **Weight Tying**（`wte.weight` 与 `lm_head.weight`），与「ED 是否共享 src/tgt embedding」是另一类设计。

### Mask 约定（现有手写 attention）

本仓库手写 attention 沿用 Annotated 约定：

- mask 中 **0 = 屏蔽**，非 0 = 允许；填充值为 `-1e9`。

若日后接入 `scaled_dot_product_attention`：

- SDPA 是接口；FlashAttention 是可能被选中的后端之一。
- Bool `attn_mask`：`True` = 允许（与 `nn.MultiheadAttention` 的 `key_padding_mask` 相反）。
- `dropout_p` 在 `eval` 时须显式 `0.0`。
- Decoder-only 可用 `is_causal=True`，不必总构造 subsequent mask。

以上放入 Phase C 注释，**不作为 Phase A/B 重构动机**。

### 训练目标

| 模型 | 目标 |
|------|------|
| Encoder–Decoder | Target token Cross Entropy，可选 Label Smoothing（现有实现可用 KL 形式） |
| Decoder-only | Next-token Cross Entropy，可选 Label Smoothing |

两边都可以是 CE；Label Smoothing 不是 ED 专属。

### Shifted Labels（Decoder-only 数据）

必须保证 \(\operatorname{shape}(x) = \operatorname{shape}(y)\)，位置 \(t\) 的输出预测位置 \(t+1\)：

```python
# 写法 A
x = data[:, :-1]
y = data[:, 1:]

# 写法 B（定长 block，nanoGPT 风格）
x = data[:, :block_size]
y = data[:, 1:block_size + 1]
```

接口可用 `(x, y)` 张量对；不强制 `{input_ids, targets}` 字典。

## 3. 目标目录

```text
src/
├── model/
│   ├── shared/
│   │   ├── attention.py
│   │   ├── feed_forward.py
│   │   ├── normalization.py
│   │   ├── embedding.py
│   │   ├── positional_encoding.py
│   │   ├── mask.py
│   │   └── utils.py
│   │
│   ├── encoder_decoder/
│   │   ├── encoder.py
│   │   ├── decoder.py
│   │   ├── model.py              # EncoderDecoder
│   │   ├── generator.py
│   │   └── build.py              # make_encoder_decoder_model
│   │
│   ├── decoder_only/
│   │   ├── block.py              # ln_1, attn, ln_2, mlp(GELU)
│   │   ├── model.py              # DecoderOnly
│   │   └── build.py              # make_decoder_only_model
│   │                              # 不建 causal_self_attention.py（Phase B）
│   │
│   └── build.py                  # make_model(arch=...) 统一入口；兼容旧 make_model
│
├── data/
│   ├── ...                       # 现有翻译数据保留
│   └── lm/                       # 字符级 LM 数据集
│       └── char_dataset.py
│
├── train/
│   ├── optimizer.py              # build_optimizer（与 model 解耦）
│   ├── encoder_decoder.py        # Encoder–Decoder 训练循环
│   └── decoder_only.py           # Decoder-only LM 训练循环
│
├── decode/
│   ├── ...                       # 现有 greedy/beam/sample（翻译）
│   └── generate.py               # Decoder-only 自回归采样
│
├── train_encoder_decoder.py      # 翻译入口
└── train_decoder_only.py         # LM 入口
```


`refs/nanoGPT`、`refs/TinyTransformer` 保持只读对照，不并入 `src/`。

## 4. 模块归属

| 模块 | 共享 | ED | Decoder-only |
|------|------|----|-----|
| `attention()` / `MultiHeadedAttention` | ✅ 外部 mask | Encoder / Decoder / Cross 各建实例 | Block 内因果 mask |
| FFN | ✅ | 默认 ReLU | 默认 GELU（可复用类，激活可配） |
| `LayerNorm` / `SublayerConnection` | ✅ | EncoderLayer / DecoderLayer | 可用 Sublayer 或等价手写双残差 |
| Embedding | ✅ 类 | src / tgt 各一套 | 单 `wte`；可选 weight tying |
| 位置编码 | 正弦保留；另加可学习 PE | 默认正弦 | 默认可学习（对照可用正弦） |
| `subsequent_mask` | ✅ | Decoder tgt_mask | Decoder-only causal mask |
| Generator / lm_head | — | `Generator`（Linear + log_softmax） | `lm_head`（Linear → logits；loss 用 CE） |

## 5. 分阶段实施

### Phase A — 整理现状（行为不变）

1. 将 `src/model/transformer/*` 拆到 `shared/` 与 `encoder_decoder/`。
2. `mask.py` 迁入 `shared/mask.py`。
3. `make_encoder_decoder_model(...)`；`model.build.make_model` 保留为兼容别名。
4. 更新所有 import；翻译训练 / `forward_check` / `run_model_example` 仍可跑。
5. 文档与目录注释去掉「论文原式」措辞。

### Phase B — Decoder-only 最小可跑

1. `decoder_only/block.py`：Pre-LN 双残差；attn 用 shared `MultiHeadedAttention` + `subsequent_mask`。
2. `decoder_only/model.py`：`wte` + 可学习 `wpe` + dropout → `N × DecoderOnlyBlock` → `ln_f` → `lm_head`；可选 weight tying。
3. `data/lm/char_dataset.py`：读纯文本，按 `block_size` 滑窗；`x, y` 等长 shift。
4. `decode/generate.py`：温度 / top-k 采样（对齐 nanoGPT 循环）。
5. `train_decoder_only.py` + `train/decoder_only.py`：小配置可在 CPU 上跑通若干 step。
6. 默认数据：仓库内放一小段示例文本，或说明如何指向本地 `.txt`（不强制拉 openwebtext）。

### Phase C — 对照开关（后置，本分支可只留钩子）

| 实验 | 学习内容 |
|------|----------|
| 手写 Attention vs SDPA | 数学实现与框架接口 |
| SDPA 不同 Backend | Flash / Mem-Efficient / Math |
| Fused QKV vs 3×Linear | 参数布局 |
| `pos_encoding`: sin vs learned | 位置信息注入方式 |
| `activation`: relu vs gelu | GPT-2 习惯 |
| weight tying / `c_proj` 缩放 init | 训练稳定性 |

本分支 Phase B 实现：可学习 PE、GELU、weight tying 默认开启；正弦 / ReLU 作为参数保留即可，完整实验表可后续补。

## 6. 配置

```python
# 概念结构（实现时落到 config.py 的 dict 或分组函数）
{
  "arch": "encoder_decoder",  # or "decoder_only"
  "d_model": 512,
  "n_layer": 2,
  "n_head": 8,
  "dropout": 0.1,
  # ED（现有字段保留）
  "d_ff": 2048,
  "dataset": "Helsinki-NLP/opus-100",
  ...
  # Decoder-only
  "block_size": 128,
  "vocab_size": None,          # 字符级由数据决定
  "pos_encoding": "learned",   # or "sinusoidal"
  "activation": "gelu",
  "weight_tying": True,
  "bias": True,
  "lm_text_path": "data/lm/input.txt",
  "lm_batch_size": 32,
  "lm_lr": 3e-4,
  "lm_max_steps": 500,
}
```

## 7. 验收标准

### Phase A

- [x] `uv run python src/forward_check.py` 通过。
- [x] 现有 import 路径无断裂（或兼容层齐全）。
- [x] 目录与本文第 3 节一致；无残留空的 `transformer/` 包（或仅留 re-export 过渡，优先直接迁完）。

### Phase B

- [x] `make_decoder_only_model` 可构造；前向 `logits` 形状 `(B, T, vocab)`。
- [x] 一步训练：`loss` 有限且反向无报错。
- [x] `generate` 能从 prompt 续写若干 token。
- [x] README 补充 Decoder-only / LM 入口说明。

### 学习产出（跑通后应能口头回答）

- Encoder Self-Attention 与 Causal Self-Attention 的区别？
- Decoder 为什么需要 Cross-Attention？
- Decoder-only 为什么不需要 Encoder？
- Pre-LN 与 Post-LN 的区别？
- GPT-2 相对原始 Transformer 做了哪些结构选择？

## 8. 实施顺序（本分支）

1. 写入本文档（本文件）。
2. Phase A 迁目录与修 import。
3. Phase B 实现 Decoder-only + 字符 LM + generate + 训练入口。
4. 更新 `README.md`。
5. 本地冒烟：`forward_check` + Decoder-only 前向/一步训练。

---

*修订说明：综合项目方案讨论，采纳 DecoderOnlyBlock 双残差、Causal SA 教学口径、Shifted Labels 等长、Pre-LN 非 2017 原文、Loss/CE 表述、SDPA≠Flash 等修正；Phase B 不建多余因果注意力抽象层。代码标签统一为 `encoder_decoder` / `decoder_only`。*
