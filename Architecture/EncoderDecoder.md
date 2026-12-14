# Encoder-Only vs Encoder-Decoder vs Decoder-Only



```mermaid
flowchart LR
  subgraph encOnly [EncoderOnly]
    In1[Input] --> BiAttn[BidirectionalAttn] --> Rep[ContextualRep] --> Head[TaskHead]
  end
  subgraph decOnly [DecoderOnly]
    Pref[Prefix] --> Causal[CausalAttn] --> Next[NextToken]
  end
  subgraph encDec [EncoderDecoder]
    Src[Source] --> Enc[EncoderBi] --> Mem[Memory]
    Tgt[TargetPrefix] --> Dec[DecoderCausal]
    Mem --> Cross[CrossAttn]
    Dec --> Cross --> Out[NextTargetToken]
  end
```

## 总览对比

| 维度         | Encoder-Only                         | Encoder-Decoder                                                      | Decoder-Only                         |
| ------------ | ------------------------------------ | -------------------------------------------------------------------- | ------------------------------------ |
| 代表模型     | BERT                                 | T5                                                             | GPT                   |
| 注意力       | 双向自注意力                         | Encoder 双向自注意力 + Decoder 因果自注意力 + Cross-Attention | 因果自注意力    |
| 可见范围 | 完整输入序列     | Encoder 双向编码完整源序列；Decoder 对目标序列进行因果自注意力，并通过 Cross-Attention 读取 Encoder 的输出，自回归生成目标序列 | 自身当前位置及之前的 Token   |
| 训练目标     | MLM | Seq2Seq                                               | CLM / Next Token Prediction          |
| 典型输出用法 | 上下文表示 → 分类 / NER / Embedding 头 | 条件于源序列，逐 Token 生成目标序列                                  | 用当前位置表示预测下一 Token 并追加  |
| 常见擅长任务 | 分类、抽取、Embedding        | 翻译、摘要、改写等输入理解和输出生成可以分工的任务                 | 续写、对话、代码、通用生成           |



## Encoder-Only

核心：双向上下文编码（Bidirectional Encoding）

输入序列完整可见，每个 Token 可以同时利用左右上下文，生成上下文表示。

主干输出为：
$$
H \in \mathbb{R}^{L\times d}
$$
常见任务：

- Classification：取 `[CLS]` 或池化表示，接分类头。
- NER：对每个 Token 的表示进行序列标注。实体识别可对每个位置打标签。
- Embedding：将序列表示映射为向量。
- Reranking：对输入文本对进行相关性判断。

代表训练目标：MLM（Masked Language Modeling）

随机遮盖部分 Token，根据双向上下文预测被遮盖的内容。



## Decoder-Only

核心：因果自回归生成（Causal Autoregressive Generation）

每个位置只能读取当前位置及之前的 Token，不能读取未来 Token。

通过 Shifted Labels 将输入与预测目标错开一位，训练模型预测下一个 Token。

Causal Mask：
$$
M_{ij}= \begin{cases} 0 & j\leq i\\ -\infty & j>i \end{cases}
$$
Next Token Prediction：
$$
P(x)=\prod_{t=1}^{T}P(x_t|x_{<t})
$$
训练时可以并行计算所有位置的预测损失；推理时必须逐 Token 生成，因为后续 Token 依赖前面已经生成的内容。

典型特点：

- 自回归生成（Autoregressive Generation）
- 训练与推理遵循相同的因果约束，天然适合逐 Token 自回归生成
- Prompt、上下文和生成结果处于同一序列，靠因果自注意力使用



## Encoder-Decoder

核心：双向编码 + 条件自回归生成（Conditional Generation）

以翻译为例：

```
Source: I love apples
Target: 我爱苹果
```

结构分工：

1. Encoder：双向编码完整 Source，得到 \(H_{enc}\)。
2. Decoder Self-Attention：因果读取已经生成的 Target Prefix。
3. Cross-Attention：读取 Encoder 输出，利用源序列信息。

Cross-Attention：
$$
Q=X_{dec}W_Q
$$

$$
K=H_{enc}W_K,\quad V=H_{enc}W_V
$$

$$
Attention(Q,K,V)= Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$


其中 Q 来自 Decoder，K/V 来自 Encoder。

典型特点：

- Source 和 Target 分开处理。
- Encoder 可以完整理解输入。
- Decoder 根据源序列条件逐 Token 生成目标。
- Encoder 输出可以在生成过程中复用。



翻译时原文与译文是两条序列。以「I love apples」→「我爱苹果」为例：原文完整给定，译文逐步产生。

- Encoder 用双向自注意力编码全部原文，得到 \(S \times d\)
- Decoder 对目标前缀做因果自注意力，再通过 **Cross-Attention** 读原文表示：Q 来自目标侧，K/V 来自 Encoder 输出
- 单个注意力头中，交叉注意力权重形状为 \(T \times S\)；原文与译文 Token 数不必一一对应

生成时 Encoder 输出可复用，Decoder 持续扩展目标前缀。T5 把多种 NLP 任务统一成 Text-to-Text；这类模型同样是逐 Token 自回归生成，并非一次吐出整段译文。

源序列完整可读符合任务设定；需要防偷看的是**未来目标 Token**。训练时即使完整译文已知，目标侧自注意力仍须遵守因果掩码。



## 为何通用大模型常选 Decoder-only

核心原因：Next Token Prediction 将不同任务统一为一种自回归语言建模问题。



1. 不同任务可以统一转换为文本续写，统一使用：

$$
P(x)=\prod_{t=1}^{T}P(x_t|x_{<t})
$$


不需要为每种任务设计独立的模型结构和预测目标。

2. 训练流程可以保持一致的生成形式，预训练与后训练都可以围绕同一生成接口展开。

3. 自回归结构天然适合逐 Token 生成，Prompt 可以直接作为生成前缀，Few-shot 示例通过 Attention 提供上下文中的任务模式，不需要更新模型参数，同一模型可以通过 Prompt 和训练数据适配多种理解与生成任务。

4. Decoder-Only + Next Token Prediction 已形成成熟的大规模训练路线，在数据、参数规模和计算资源扩展下展现出强大的 Scaling 能力。

虽然 Decoder-Only 天然是生成式的，但通过 Prompt 设计，它也能做理解任务。反过来，EncoderOnly 就做不了生成。



| 现象                    | 底层原理                       | 关键理解                                                     |
| ----------------------- | ------------------------------ | ------------------------------------------------------------ |
| Prompt 最后一句影响生成 | 自回归生成                     | 模型根据完整上下文预测下一个 Token，末尾指令直接影响当前生成分布 |
| Few-shot 有效           | In-context Learning            | 模型通过 Attention 利用示例，从上下文中归纳任务模式，不需要更新参数 |
| System Prompt 有效      | 消息角色与指令层级 + Attention | System Message 提供全局行为约束，后续生成可以利用其中的信息  |



### Trade-offs

| 优势                             | 局限                             |
| -------------------------------- | -------------------------------- |
| 统一训练目标和生成接口           | 标准因果注意力不能回看后续 Token |
| 天然适合自回归生成               | 生成需要逐 Token 进行            |
| 适合多任务和 In-context Learning | 长上下文推理成本较高             |
| 规模化训练路线成熟               | 对纯编码、检索等任务不一定最经济 |



## 实际选型

| 需求                         | 可优先评估                         | 需要验证什么                                       |
| ---------------------------- | ---------------------------------- | -------------------------------------------------- |
| 固定类别分类、实体抽取、文本表示 | Encoder-only + 对应任务头          | 准确率 / F1、吞吐延迟；检索还需匹配相似度训练目标  |
| 对话、开放续写、代码生成     | Decoder-only                       | 任务正确率、指令遵循、首 Token 延迟与生成速度      |
| 输入输出明确分开的翻译、摘要、改写 | Encoder-Decoder，也可对比 Decoder-only | 信息保真、任务质量、不同长度下的总延迟与显存       |

固定几个标签时，先试较小任务模型，别默认用大模型生成再解析。需要自由回答、多轮上下文与多任务共用接口时，再评估生成式模型。已有模型能完成任务时，通常先评估现成方案或适配，不必为换架构重新预训练。比较时固定测试集与硬件，先设质量门槛再比成本；生成模型还要统一输出长度与解码设置。





