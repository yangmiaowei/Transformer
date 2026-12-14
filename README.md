# Transformer 英译中

一个小型 encoder-decoder Transformer，用 [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) 的英中句对做翻译。结构来自 [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)，也就是 Vaswani et al. 2017 的编码器–解码器：缩放点积注意力、正弦位置编码、Pre-LN 残差、标签平滑和 Noam 学习率都按原文实现。

和原文的差别在规模。层数是 2 层，在 CPU 上训练；数据用训练集前 2000 句、验证集前 200 句。英文按词切分，中文按字切分，两套词表。公式、掩码和训练目标的逐步说明见 [原理.md](原理.md)。

## 环境

需要 Python 3.14。依赖是 PyTorch 和 Hugging Face `datasets`，锁在 `uv.lock` 里。

```bash
uv sync
```

## 训练

```bash
uv run python src/train.py
```

默认 5 个 epoch，每批 16 句。词表不存在时会从训练集现建，并写到 `opus100_en_zh_vocab.pt`。每个 epoch 存一次权重，结束后再存最终权重：

- `checkpoints/opus100_en_zh_00.pt` … `checkpoints/opus100_en_zh_04.pt`
- `checkpoints/opus100_en_zh_final.pt`

改层数、宽度、学习率或数据切分，都在 `src/config.py` 的 `default_config()`。`d_ff`、头数和 dropout 用 `make_model` 的默认值：2048、8、0.1。

## 查看译文

```bash
uv run python src/run_model_example.py
uv run python src/run_model_example.py --decode beam --beam-size 4
uv run python src/run_model_example.py --decode sample --temperature 0.8 --top-k 10
```

加载 `checkpoints/opus100_en_zh_final.pt`，在验证集上取 10 句，打印英文原文、中文参考译文和模型译文。

| `--decode` | 行为 |
| --- | --- |
| `greedy` | 默认。每步取概率最大的 token |
| `beam` | 集束搜索，用 `--beam-size` 和 `--length-penalty` |
| `sample` | 按 `--temperature` 和 `--top-k` 采样 |

`uv run python src/forward_check.py` 只跑一个 batch 的前向，打印解码器隐状态和对数概率的形状。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/model/` | 嵌入、位置编码、注意力、前馈、编码器、解码器、掩码 |
| `src/data/` | 分词、词表、组 batch |
| `src/loss/` | 标签平滑和按 token 平均的 KL |
| `src/train/` | Adam、Noam 学习率、训练循环 |
| `src/decode/` | 贪心、beam search、采样 |
| `src/inference/` | 把验证集上的译文打出来 |
| `src/train.py` 等 | 训练、前向检查、示例推理入口 |
