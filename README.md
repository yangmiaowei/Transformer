# Transformer：Encoder–Decoder × Decoder-only

同一仓库内对照实现两种架构：

1. **Encoder–Decoder**：Annotated Transformer 风格，OPUS-100 英译中。
2. **Decoder-only**：共享底层算子，字符级语言模型（GPT-2 / nanoGPT 风格）。

整合方案与阶段说明见 [ED_GPT_Integration.md](ED_GPT_Integration.md)。当前实现为 **Pre-LN**（与 Vaswani 2017 的 Post-LN 不同）。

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

`uv run python src/forward_check.py` 只跑一个 batch 前向，检查解码器与 generator 形状。

## Decoder-only（字符 LM）

```bash
uv run python src/train_decoder_only.py
```

默认读 `src/data/lm/input.txt`（莎士比亚片段），按 `block_size` 滑窗，**x / y 等长 shift**（位置 t 预测 t+1）。训练结束后保存 `checkpoints/decoder_only_char_final.pt` 并打印一段采样。超参见 `src/train/decoder_only.py` 的 `default_decoder_only_config()`。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/model/shared/` | 注意力、FFN、LayerNorm、嵌入、位置编码、mask |
| `src/model/encoder_decoder/` | Encoder / Decoder / Generator 与组装（`model.py`） |
| `src/model/decoder_only/` | Decoder-only Block、LM 与组装（`model.py`） |
| `src/data/` | 翻译数据；`data/lm/` 字符 LM |
| `src/loss/` | 标签平滑（翻译） |
| `src/train/` | `encoder_decoder.py` / `decoder_only.py` 训练编排；`optimizer.py` 统一优化器 |
| `src/decode/` | 翻译 greedy/beam/sample；`generate.py` 为 Decoder-only |
| `ED_GPT_Integration.md` | 整合方案（本分支依据） |
| `refs/` | nanoGPT / TinyTransformer 只读对照 |

## 学习对照要点

- Decoder-only 与 ED Decoder 的 **masked self-attention 同机制**；Decoder-only **无 Encoder、无 Cross-Attention**。
- Shared 共享的是**实现与接口**，不是参数实例（Decoder-only 的 weight tying 是另类共享）。
- Pre-LN：`x + Sublayer(LN(x))`，残差必须接到原始 `x` 上。
