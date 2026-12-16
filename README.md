# Transformer：Encoder–Decoder × Decoder-only

同一仓库内对照实现两种架构（**Pre-LN**，与 Vaswani 2017 的 Post-LN 不同）：

1. **Encoder–Decoder**：Annotated Transformer 风格，OPUS-100 英译中。
2. **Decoder-only**：共享底层算子，字符级语言模型（GPT-2 / nanoGPT 风格）。

## 参考实现

| 来源 | 链接 | 本仓库中的角色 |
| --- | --- | --- |
| The Annotated Transformer | https://nlp.seas.harvard.edu/annotated-transformer/ | Encoder–Decoder 教学骨架（Pre-LN、mask、损失与 Noam） |
| TinyTransformer（Datawhale） | https://github.com/datawhalechina/tiny-universe/tree/main/content/TinyTransformer | 模块对照；能力已拆入 `src/`（见下表） |
| nanoGPT（Karpathy） | https://github.com/karpathy/nanoGPT | Decoder-only LM、分组 AdamW、`generate` 采样循环 |

本地只读副本仍在 `refs/`，**不作为运行入口**。

## TinyTransformer → `src/` 对照

Tiny 的模块能力已整合进项目代码；**没有**把 Tiny 那种「同一序列同时过 Encoder+Decoder」收成第三种正式架构。

| TinyTransformer | 本仓库 |
| --- | --- |
| `attention` / `MultiHeadAttention` | `src/model/shared/attention.py` |
| `MLP` | `src/model/shared/feed_forward.py` |
| `LayerNorm` | `src/model/shared/normalization.py` |
| `PositionalEncoding`（正弦） | `src/model/shared/positional_encoding.py`（ED 默认）；DO 默认可学习 `wpe` |
| `Encoder` / `EncoderLayer` | `src/model/encoder_decoder/encoder.py` |
| `Decoder` / `DecoderLayer` | `src/model/encoder_decoder/decoder.py` |
| 整模 `Transformer` + `lm_head` | 拆成 `encoder_decoder/` 与 `decoder_only/` 两套组装 |
| `get_num_params` | 两个 `model.py` 上的同名方法 |
| `configure_optimizers` | `src/train/optimizer.py` 的 `build_optimizer`（与模型解耦） |
| `generate` | `src/decode/generate.py` |

刻意修正：Tiny 部分 Layer 先 `x = ln(x)` 再接到残差上；本仓库 Pre-LN 为完整双残差 \(x + \mathrm{Sublayer}(\mathrm{LN}(x))\)。

## 环境

需要 Python 3.14。依赖是 PyTorch 和 Hugging Face `datasets`，锁在 `uv.lock` 里。

```bash
uv sync
```

## Encoder–Decoder（翻译）

```bash
uv run python src/train_encoder_decoder.py
```

默认 5 个 epoch，每批 16 句。词表不存在时会从训练集现建。改层数、宽度等见 `src/config.py`。

查看译文：

```bash
uv run python src/run_model_example.py
uv run python src/run_model_example.py --decode beam --beam-size 4
uv run python src/run_model_example.py --decode sample --temperature 0.8 --top-k 10
```

`uv run python src/forward_check.py` 只跑一个 batch 前向，检查解码器与 `lm_head` 形状。

默认配置（`src/config.py` / `make_model`）：

| 项 | 值 |
| --- | --- |
| N | 2 |
| d_model / heads / d_ff | 512 / 8 / 2048 |
| dropout / 标签平滑 | 0.1 / 0.1 |
| warmup / batch / epoch | 400 / 16 / 5 |
| 数据 | OPUS-100 `en-zh`，训练前 2000 句，验证前 200 句 |

## Decoder-only（字符 LM）

```bash
uv run python src/train_decoder_only.py
```

默认读 `src/data/lm/input.txt`，按 `block_size` 滑窗，**x / y 等长 shift**（位置 \(t\) 预测 \(t+1\)）。结束后保存 `checkpoints/decoder_only_char_final.pt` 并采样。超参见 `src/train/decoder_only.py`。

```python
# Shifted labels（与 nanoGPT 一致）
x = data[:, :block_size]
y = data[:, 1:block_size + 1]
```

## 目录

```text
src/
├── model/
│   ├── shared/                 # 注意力、FFN、LN、嵌入、位置、mask
│   ├── encoder_decoder/        # Encoder / Decoder / lm_head / model.py
│   ├── decoder_only/           # block / model.py（wte+wpe+blocks+lm_head）
│   └── build.py                # make_model_by_arch(...)
├── train/
│   ├── optimizer.py            # build_optimizer（Adam / 分组 AdamW）
│   ├── encoder_decoder.py
│   └── decoder_only.py
├── decode/                     # ED: greedy/beam/sample；DO: generate.py
├── train_encoder_decoder.py
└── train_decoder_only.py
```

## 架构关系

| 位置 | Attention | Mask |
| --- | --- | --- |
| Encoder | Bidirectional Self-Attention | Padding |
| ED Decoder masked self-attn | Causal Self-Attention | Causal ∧ Padding |
| ED Decoder cross-attn | Cross-Attention | Src Padding |
| Decoder-only | Causal Self-Attention | Causal（定长 LM 可暂无 padding） |

Decoder-only 与 ED Decoder **共享因果自注意力机制**；去掉 Encoder 与 Cross-Attention，整模做成自回归 LM——不是「只是 mask 变严」。

### Pre-LN vs Post-LN

本仓库 `SublayerConnection` 为 Pre-LN：

\[
x + \operatorname{Sublayer}(\operatorname{LN}(x))
\]

Vaswani 2017 原文为 Post-LN：\(\operatorname{LN}(x + \operatorname{Sublayer}(x))\)。Annotated Transformer 与 GPT-2 / nanoGPT 均为 Pre-LN。

### Shared 语义

- **共享**：实现、接口、数学定义。
- **不共享**：默认各自 Embedding / Linear 参数实例。
- Decoder-only 可选 **weight tying**（`wte` 与 `lm_head`）。

手写 attention 的 mask：**0 = 屏蔽**，非 0 = 允许（Annotated 约定）。

### 模块归属

| 模块 | 共享 | Encoder–Decoder | Decoder-only |
| --- | --- | --- | --- |
| Attention / FFN / LN | ✅ | 各层独立实例 | Block 内因果 mask |
| Embedding | ✅ 类 | src / tgt 各一套 | 单 `wte` |
| 位置编码 | ✅ | 默认正弦 | 默认可学习 `wpe` |
| `subsequent_mask` | ✅ | Decoder `tgt_mask` | 因果 mask |
| 词表投影 | — | `LMHead`（Linear + log_softmax） | `lm_head`（Linear → logits） |

优化器统一走 `train.optimizer.build_optimizer`：ED 默认 Adam + Noam；DO 默认分组 AdamW。

## 原理摘要（Encoder–Decoder）

翻译写成条件概率 \(P(y \mid x)=\prod_t P(y_t \mid y_{<t}, x)\)。编码器把英文收成 `memory`；解码器在中文前缀上预测下一步。

```mermaid
flowchart TB
  src["英文 src"] --> enc["Encoder × N"]
  enc --> mem["memory"]
  tgt["解码器输入 tgt"] --> dec["Decoder × N"]
  mem --> dec
  dec --> head["lm_head → log 概率"]
```

Teacher forcing：`tgt` 去掉最后一个 token，标签 `tgt_y` 去掉第一个（见 `src/data/batch.py`）。`EncoderDecoder.forward` 返回解码器隐状态，词表概率由 `lm_head` 另行计算。

英文按词、中文按字；特殊符号 `<s>` / `</s>` / `<blank>` / `<unk>`。源 / 目标 pad 各自词表的 `<blank>`。单句最长 64（含首尾标记）。

### 嵌入与位置

词嵌入 × \(\sqrt{d_{model}}\)，再加正弦位置编码（`src/model/shared/embedding.py`、`positional_encoding.py`）。注意力本身对置换不敏感，顺序靠位置编码与因果掩码补上。

### 缩放点积注意力

\[
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\]

实现：`src/model/shared/attention.py`。mask 为 0 的位置填 \(-10^9\)。

| 掩码 | 含义 |
| --- | --- |
| `src_mask` | 源端非 pad |
| `subsequent_mask` | 下三角：不能看未来 |
| `tgt_mask` | 二者相与 |

三种注意力共用同一套多头实现：Encoder 自注意；Decoder 因果自注意；Cross-Attention 的 \(Q\) 来自目标、\(K/V\) 来自 `memory`。

### 损失与学习率

`lm_head` 输出 log 概率，训练用标签平滑 \(\varepsilon=0.1\) 的 KL（`src/loss/`）。优化器 Adam（\(\beta=(0.9,0.98)\)），学习率为 Noam（`src/train/scheduler.py`）：

\[
\mathrm{lr}=d_{model}^{-0.5}\cdot\min(step^{-0.5},\; step\cdot warmup^{-1.5})
\]

### 生成

编码器只跑一次；解码器从 `<s>` 逐步扩展前缀（无 KV cache）。策略在 `src/decode/`：greedy / beam / temperature·top-k 采样。

### 与论文 / notebook 的差别

| 位置 | 论文或 Annotated | 本仓库 |
| --- | --- | --- |
| 任务 | Multi30k / WMT | OPUS-100 英译中，2k+200 句 |
| 深度 | N = 6 | N = 2 |
| 分词 | spaCy / BPE | 英文词、中文字 |
| batch | 按 token 凑批 | 固定 16 句 |
| warmup | 4000 | 400 |
| 归一化 | 论文 Post-LN；notebook Pre-LN | 跟 notebook |
| 权重共享 | 论文常绑 embedding / 输出 | 三套参数分开 |
| 解码 | notebook 仅贪心 | 另加 beam / sample |

## 学习对照要点

- Encoder Self-Attention 与 Causal Self-Attention 的区别？
- Decoder 为什么需要 Cross-Attention？Decoder-only 为什么不需要？
- Pre-LN 与 Post-LN？残差必须接到原始 \(x\) 上。
- Shared 共享的是实现与接口，不是参数实例。
