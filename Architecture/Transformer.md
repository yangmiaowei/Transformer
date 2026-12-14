Transformer

[TOC]



## ToDo

Annotated Transformer 项目作为主线，把八股整理成一套知识体系：

1. **整体架构**：Encoder、Decoder、Encoder-Decoder、Decoder-Only
2. **输入表示**：Token Embedding、Positional Encoding、Embedding 维度
3. **Attention**：Q/K/V、Scaled Dot-Product Attention、Multi-Head Attention
4. **Mask**：Padding Mask、Causal Mask
5. **Transformer Block**：残差连接、LayerNorm、FFN
6. **训练机制**：Teacher Forcing、交叉熵、Label Smoothing
7. **推理机制**：自回归生成、Greedy、Beam Search、KV Cache
8. **局限与优化**：上下文窗口、长序列复杂度、RoPE、GQA、FlashAttention
9. 训练目标

每一个八股问题，都能对应到代码里的一个模块：公式；数据流；张量维度；代码实现；为什么这么设计，以及有什么局限。

1. 张量维度

2. Mask区别：

   Padding Mask： 忽略补齐出来的无效 Token。

   Causal Mask： 阻止模型看到未来的 Token。

3. 训练与推理的区别： 训练时通常可以并行计算各个位置的预测；生成时则要根据已经生成的 Token 逐步产生后续内容

- RMSNorm
- SwiGLU
- GQA
- KV Cache











![Transformer](images/Transformer.png)



## Encoder

1. 假设输入：

```
I love you
```

2. 经过 Tokenizer，得到三个 Token：

```
tokens = ["I", "love", "you"]
```



3. 

假设模型配置如下：

| 参数                | 符号          | 数值  | 含义                                                         |
| ------------------- | ------------- | ----- | ------------------------------------------------------------ |
| Batch Size          | $B$           | 2     | 一次处理 2 条句子                                            |
| Sequence Length     | $S$           | 3     | 当前输入决定，每条句子有 3 个 Token                          |
| Embedding Dimension | ${d_{model}}$ | 512   | 每个 Token 被表示为一个 512 维向量                           |
| Attention Head 数量 | $h$           | 8     | 把 Attention 分成 8 个头                                     |
| 每个 Head 的维度    | $d_k$         | 64    | 每个头内部的向量维度，根据计算得出：$d_k = d_v = \frac{d_{model}}{h} =\frac{512}{8}=64$ |
| FFN 中间层维度      | $d_ff$        | 2048  |                                                              |
| 词表大小            | $V$           | 30000 |                                                              |

约定张量维度记法：
$$
X \in \mathbb{R}^{B\times S\times d_{model}}
$$


也就是：

```
[batch_size, sequence_length, embedding_dim]
```

例如：

```
X.shape = [2, 3, 512]
```



### 2. Tokenizer + Embedding

Tokenizer 首先把文本转成 Token ID：

```
tokens = ["I", "love", "you"]
token_ids = [12, 35, 89]
```

假设词表有 30000 个 Token，每个 Token 都有一个 512 维的 Embedding。

Embedding 本质上就是一个可学习的矩阵：
$$
E\in\mathbb{R}^{V\times d_{model}}
$$


因此：
$$
E\in\mathbb{R}^{30000\times512}
$$


通过 Token ID 查表：

```
embedding = nn.Embedding(30000, 512)
X = embedding(token_ids)
```

得到：

```
X.shape = [2, 3, 512]
```

这里发生了什么？

- 原来每个 Token 是一个整数 ID。
- 现在每个 Token 变成一个 512 维向量。
- 3 个 Token 就组成一个 3×512 的矩阵。
- 两条句子组成一个 `[2, 3, 512]` 的张量。

注意：Embedding 没有把三个 Token 变成一个 Token，而是给每个 Token 分配了一个 512 维的向量。





### 3. Positional Encoding

Transformer 本身没有循环结构，也没有天然的顺序概念。

<svg xmlns="http://www.w3.org/2000/svg" width="644" height="483" viewBox="0 0 644 483" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif">   <rect x="0" y="0" width="644" height="483" fill="#FFFFFF"/>    <!-- 标题 -->   <text x="16" y="22" font-size="19" font-weight="bold" fill="#2B2B2B">正弦位置编码：低维转得快分近处，高维转得慢分远处</text>   <text x="16" y="41" font-size="12.5" fill="#666666">PE(pos, 2i) = sin(pos / 10000^(2i/d)) · 以 d = 512 为例，横轴为位置 0—50</text>    <!-- 右上角 logo（简化） -->   <g>     <rect x="602" y="6" width="28" height="28" rx="3" fill="#2E86C1"/>     <text x="616" y="26" font-size="13" font-weight="bold" fill="#FFFFFF" text-anchor="middle">R</text>   </g>    <!-- 水平基准线 -->   <line x1="118" y1="81" x2="430" y2="81" stroke="#EEEEEE" stroke-width="1"/>   <line x1="118" y1="146" x2="430" y2="146" stroke="#EEEEEE" stroke-width="1"/>   <line x1="118" y1="208" x2="430" y2="208" stroke="#EEEEEE" stroke-width="1"/>   <line x1="118" y1="276" x2="430" y2="276" stroke="#EEEEEE" stroke-width="1"/>    <!-- 波形 -->   <path d="M118.0,81.0 L119.6,76.5 L121.1,72.4 L122.7,68.7 L124.2,65.9 L125.8,63.9 L127.4,63.0 L128.9,63.3 L130.5,64.6 L132.0,67.0 L133.6,70.2 L135.2,74.1 L136.7,78.5 L138.3,82.9 L139.8,87.3 L141.4,91.3 L143.0,94.6 L144.5,97.1 L146.1,98.6 L147.6,99.0 L149.2,98.3 L150.8,96.5 L152.3,93.7 L153.9,90.1 L155.4,86.0 L157.0,81.6 L158.6,77.1 L160.1,72.9 L161.7,69.2 L163.2,66.2 L164.8,64.1 L166.4,63.1 L167.9,63.2 L169.5,64.4 L171.0,66.6 L172.6,69.8 L174.2,73.6 L175.7,77.9 L177.3,82.4 L178.8,86.8 L180.4,90.8 L182.0,94.2 L183.5,96.8 L185.1,98.5 L186.6,99.0 L188.2,98.4 L189.8,96.8 L191.3,94.1 L192.9,90.7 L194.4,86.6 L196.0,82.2 L197.6,77.7 L199.1,73.4 L200.7,69.6 L202.2,66.5 L203.8,64.3 L205.4,63.2 L206.9,63.1 L208.5,64.2 L210.0,66.3 L211.6,69.3 L213.2,73.0 L214.7,77.3 L216.3,81.8 L217.8,86.2 L219.4,90.3 L221.0,93.8 L222.5,96.5 L224.1,98.3 L225.6,99.0 L227.2,98.6 L228.8,97.0 L230.3,94.5 L231.9,91.2 L233.4,87.2 L235.0,82.8 L236.6,78.3 L238.1,74.0 L239.7,70.1 L241.2,66.9 L242.8,64.6 L244.4,63.3 L245.9,63.1 L247.5,64.0 L249.0,65.9 L250.6,68.8 L252.2,72.5 L253.7,76.7 L255.3,81.2 L256.8,85.6 L258.4,89.8 L260.0,93.4 L261.5,96.2 L263.1,98.1 L264.6,99.0 L266.2,98.7 L267.8,97.3 L269.3,94.9 L270.9,91.6 L272.4,87.7 L274.0,83.4 L275.6,78.9 L277.1,74.5 L278.7,70.6 L280.2,67.3 L281.8,64.8 L283.4,63.4 L284.9,63.0 L286.5,63.8 L288.0,65.6 L289.6,68.4 L291.2,72.0 L292.7,76.1 L294.3,80.6 L295.8,85.0 L297.4,89.2 L299.0,92.9 L300.5,95.9 L302.1,97.9 L303.6,98.9 L305.2,98.8 L306.8,97.5 L308.3,95.3 L309.9,92.1 L311.4,88.3 L313.0,84.0 L314.6,79.5 L316.1,75.1 L317.7,71.1 L319.2,67.7 L320.8,65.1 L322.4,63.5 L323.9,63.0 L325.5,63.6 L327.0,65.3 L328.6,68.0 L330.2,71.5 L331.7,75.6 L333.3,80.0 L334.8,84.4 L336.4,88.7 L338.0,92.5 L339.5,95.6 L341.1,97.7 L342.6,98.9 L344.2,98.9 L345.8,97.8 L347.3,95.6 L348.9,92.6 L350.4,88.8 L352.0,84.6 L353.6,80.1 L355.1,75.7 L356.7,71.6 L358.2,68.1 L359.8,65.4 L361.4,63.7 L362.9,63.0 L364.5,63.5 L366.0,65.0 L367.6,67.6 L369.2,71.0 L370.7,75.0 L372.3,79.4 L373.8,83.9 L375.4,88.2 L377.0,92.0 L378.5,95.2 L380.1,97.5 L381.6,98.8 L383.2,98.9 L384.8,98.0 L386.3,96.0 L387.9,93.0 L389.4,89.3 L391.0,85.1 L392.6,80.7 L394.1,76.2 L395.7,72.1 L397.2,68.5 L398.8,65.7 L400.4,63.8 L401.9,63.0 L403.5,63.3 L405.0,64.8 L406.6,67.2 L408.2,70.5 L409.7,74.4 L411.3,78.8 L412.8,83.3 L414.4,87.6 L416.0,91.5 L417.5,94.8 L419.1,97.2 L420.6,98.7 L422.2,99.0 L423.8,98.2 L425.3,96.3 L426.9,93.5 L428.4,89.9 L430.0,85.7" fill="none" stroke="#5B9BD5" stroke-width="1.8"/>   <path d="M118.0,146.0 L119.6,144.7 L121.1,143.5 L122.7,142.2 L124.2,141.0 L125.8,139.8 L127.4,138.7 L128.9,137.6 L130.5,136.5 L132.0,135.6 L133.6,134.6 L135.2,133.8 L136.7,133.0 L138.3,132.3 L139.8,131.7 L141.4,131.2 L143.0,130.7 L144.5,130.4 L146.1,130.2 L147.6,130.0 L149.2,130.0 L150.8,130.1 L152.3,130.2 L153.9,130.5 L155.4,130.8 L157.0,131.3 L158.6,131.8 L160.1,132.5 L161.7,133.2 L163.2,134.0 L164.8,134.9 L166.4,135.8 L167.9,136.8 L169.5,137.9 L171.0,139.0 L172.6,140.1 L174.2,141.3 L175.7,142.6 L177.3,143.8 L178.8,145.1 L180.4,146.3 L182.0,147.6 L183.5,148.8 L185.1,150.1 L186.6,151.3 L188.2,152.5 L189.8,153.6 L191.3,154.7 L192.9,155.7 L194.4,156.7 L196.0,157.6 L197.6,158.4 L199.1,159.2 L200.7,159.9 L202.2,160.5 L203.8,161.0 L205.4,161.4 L206.9,161.7 L208.5,161.9 L210.0,162.0 L211.6,162.0 L213.2,161.9 L214.7,161.7 L216.3,161.4 L217.8,161.0 L219.4,160.6 L221.0,160.0 L222.5,159.3 L224.1,158.6 L225.6,157.8 L227.2,156.9 L228.8,155.9 L230.3,154.9 L231.9,153.8 L233.4,152.7 L235.0,151.5 L236.6,150.3 L238.1,149.1 L239.7,147.9 L241.2,146.6 L242.8,145.3 L244.4,144.1 L245.9,142.8 L247.5,141.6 L249.0,140.4 L250.6,139.2 L252.2,138.1 L253.7,137.0 L255.3,136.0 L256.8,135.1 L258.4,134.2 L260.0,133.4 L261.5,132.6 L263.1,132.0 L264.6,131.4 L266.2,130.9 L267.8,130.6 L269.3,130.3 L270.9,130.1 L272.4,130.0 L274.0,130.0 L275.6,130.1 L277.1,130.4 L278.7,130.7 L280.2,131.1 L281.8,131.6 L283.4,132.2 L284.9,132.8 L286.5,133.6 L288.0,134.4 L289.6,135.3 L291.2,136.3 L292.7,137.4 L294.3,138.5 L295.8,139.6 L297.4,140.8 L299.0,142.0 L300.5,143.2 L302.1,144.5 L303.6,145.7 L305.2,147.0 L306.8,148.3 L308.3,149.5 L309.9,150.7 L311.4,151.9 L313.0,153.1 L314.6,154.2 L316.1,155.2 L317.7,156.2 L319.2,157.2 L320.8,158.0 L322.4,158.8 L323.9,159.6 L325.5,160.2 L327.0,160.7 L328.6,161.2 L330.2,161.5 L331.7,161.8 L333.3,161.9 L334.8,162.0 L336.4,162.0 L338.0,161.8 L339.5,161.6 L341.1,161.2 L342.6,160.8 L344.2,160.3 L345.8,159.7 L347.3,159.0 L348.9,158.2 L350.4,157.3 L352.0,156.4 L353.6,155.4 L355.1,154.4 L356.7,153.3 L358.2,152.1 L359.8,150.9 L361.4,149.7 L362.9,148.5 L364.5,147.2 L366.0,145.9 L367.6,144.7 L369.2,143.4 L370.7,142.2 L372.3,141.0 L373.8,139.8 L375.4,138.6 L377.0,137.5 L378.5,136.5 L380.1,135.5 L381.6,134.6 L383.2,133.7 L384.8,133.0 L386.3,132.3 L387.9,131.7 L389.4,131.1 L391.0,130.7 L392.6,130.4 L394.1,130.2 L395.7,130.0 L397.2,130.0 L398.8,130.1 L400.4,130.2 L401.9,130.5 L403.5,130.9 L405.0,131.3 L406.6,131.9 L408.2,132.5 L409.7,133.2 L411.3,134.0 L412.8,134.9 L414.4,135.9 L416.0,136.9 L417.5,137.9 L419.1,139.0 L420.6,140.2 L422.2,141.4 L423.8,142.6 L425.3,143.9 L426.9,145.1 L428.4,146.4 L430.0,147.7" fill="none" stroke="#5B9BD5" stroke-width="1.8"/>   <path d="M118.0,208.0 L119.6,208.0 L121.1,208.0 L122.7,208.0 L124.2,208.0 L125.8,208.0 L127.4,208.0 L128.9,207.9 L130.5,207.9 L132.0,207.9 L133.6,207.9 L135.2,207.9 L136.7,207.9 L138.3,207.9 L139.8,207.9 L141.4,207.9 L143.0,207.9 L144.5,207.9 L146.1,207.9 L147.6,207.8 L149.2,207.8 L150.8,207.8 L152.3,207.8 L153.9,207.8 L155.4,207.8 L157.0,207.8 L158.6,207.8 L160.1,207.8 L161.7,207.8 L163.2,207.8 L164.8,207.8 L166.4,207.8 L167.9,207.7 L169.5,207.7 L171.0,207.7 L172.6,207.7 L174.2,207.7 L175.7,207.7 L177.3,207.7 L178.8,207.7 L180.4,207.7 L182.0,207.7 L183.5,207.7 L185.1,207.7 L186.6,207.6 L188.2,207.6 L189.8,207.6 L191.3,207.6 L192.9,207.6 L194.4,207.6 L196.0,207.6 L197.6,207.6 L199.1,207.6 L200.7,207.6 L202.2,207.6 L203.8,207.6 L205.4,207.6 L206.9,207.5 L208.5,207.5 L210.0,207.5 L211.6,207.5 L213.2,207.5 L214.7,207.5 L216.3,207.5 L217.8,207.5 L219.4,207.5 L221.0,207.5 L222.5,207.5 L224.1,207.5 L225.6,207.5 L227.2,207.4 L228.8,207.4 L230.3,207.4 L231.9,207.4 L233.4,207.4 L235.0,207.4 L236.6,207.4 L238.1,207.4 L239.7,207.4 L241.2,207.4 L242.8,207.4 L244.4,207.4 L245.9,207.3 L247.5,207.3 L249.0,207.3 L250.6,207.3 L252.2,207.3 L253.7,207.3 L255.3,207.3 L256.8,207.3 L258.4,207.3 L260.0,207.3 L261.5,207.3 L263.1,207.3 L264.6,207.3 L266.2,207.2 L267.8,207.2 L269.3,207.2 L270.9,207.2 L272.4,207.2 L274.0,207.2 L275.6,207.2 L277.1,207.2 L278.7,207.2 L280.2,207.2 L281.8,207.2 L283.4,207.2 L284.9,207.2 L286.5,207.1 L288.0,207.1 L289.6,207.1 L291.2,207.1 L292.7,207.1 L294.3,207.1 L295.8,207.1 L297.4,207.1 L299.0,207.1 L300.5,207.1 L302.1,207.1 L303.6,207.1 L305.2,207.0 L306.8,207.0 L308.3,207.0 L309.9,207.0 L311.4,207.0 L313.0,207.0 L314.6,207.0 L316.1,207.0 L317.7,207.0 L319.2,207.0 L320.8,207.0 L322.4,207.0 L323.9,207.0 L325.5,207.0 L327.0,206.9 L328.6,206.9 L330.2,206.9 L331.7,206.9 L333.3,206.9 L334.8,206.9 L336.4,206.9 L338.0,206.9 L339.5,206.9 L341.1,206.9 L342.6,206.9 L344.2,206.9 L345.8,206.9 L347.3,206.9 L348.9,206.8 L350.4,206.8 L352.0,206.8 L353.6,206.8 L355.1,206.8 L356.7,206.8 L358.2,206.8 L359.8,206.8 L361.4,206.8 L362.9,206.8 L364.5,206.8 L366.0,206.8 L367.6,206.7 L369.2,206.7 L370.7,206.7 L372.3,206.7 L373.8,206.7 L375.4,206.7 L377.0,206.7 L378.5,206.7 L380.1,206.7 L381.6,206.7 L383.2,206.7 L384.8,206.7 L386.3,206.7 L387.9,206.7 L389.4,206.7 L391.0,206.6 L392.6,206.6 L394.1,206.6 L395.7,206.6 L397.2,206.6 L398.8,206.6 L400.4,206.6 L401.9,206.6 L403.5,206.6 L405.0,206.6 L406.6,206.6 L408.2,206.6 L409.7,206.6 L411.3,206.6 L412.8,206.5 L414.4,206.5 L416.0,206.5 L417.5,206.5 L419.1,206.5 L420.6,206.5 L422.2,206.5 L423.8,206.5 L425.3,206.5 L426.9,206.5 L428.4,206.5 L430.0,206.5" fill="none" stroke="#5B9BD5" stroke-width="1.8"/>   <line x1="118" y1="276" x2="430" y2="276" stroke="#5B9BD5" stroke-width="1.8"/>    <!-- 左侧维度标签 -->   <text x="19" y="86" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="14" font-weight="bold" fill="#333333">维度 2i = 0</text>   <text x="19" y="151" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="14" font-weight="bold" fill="#333333">维度 2i = 64</text>   <text x="19" y="213" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="14" font-weight="bold" fill="#333333">维度 2i = 256</text>   <text x="19" y="281" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="14" font-weight="bold" fill="#333333">维度 2i = 510</text>    <!-- 右侧标签框 -->   <rect x="467" y="67" width="166" height="34" rx="6" fill="#E3F1E4" stroke="#A6D3A6" stroke-width="1.5"/><text x="480" y="86" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="13" fill="#4CAF50" text-anchor="start">高频：相邻位置差别大</text>   <rect x="467" y="132" width="166" height="28" rx="6" fill="#F7F7F7" stroke="#E0E0E0" stroke-width="1.5"/><text x="550" y="146" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="13" fill="#333333" text-anchor="middle">中频</text>   <rect x="467" y="196" width="166" height="30" rx="6" fill="#FDEEDD" stroke="#FFBE63" stroke-width="1.5"/><text x="480" y="211" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="13" fill="#F0922F" text-anchor="start">低频：适合区分远距离</text>   <rect x="467" y="262" width="166" height="28" rx="6" fill="#F7F7F7" stroke="#E0E0E0" stroke-width="1.5"/><text x="480" y="276" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif" font-size="12" fill="#333333" text-anchor="start">极低频：50 个位置内几乎不变</text>    <!-- 横轴位置标注 -->   <text x="118" y="326" font-size="12" fill="#888888" text-anchor="start">位置 0</text>   <text x="430" y="326" font-size="12" fill="#888888" text-anchor="end">位置 50</text>    <!-- 蓝色说明框 -->   <rect x="100" y="337" width="349" height="38" rx="6" fill="#E8F1FB" stroke="#8FBEE6" stroke-width="1.5"/>   <text x="274" y="354" font-size="13" fill="#333333" text-anchor="middle">一个位置的编码 = 256 组不同频率的 (sin, cos)</text>   <text x="274" y="370" font-size="13" fill="#333333" text-anchor="middle">像同时读秒针、分针、时针：组合起来每个位置都唯一</text>    <!-- 总结句 -->   <text x="322" y="408" font-size="16" font-weight="bold" fill="#333333" text-anchor="middle">不同频率叠加 → 既能分近处，也能分远处</text>   <!-- 底部分隔线与图注 -->   <line x1="0" y1="455" x2="644" y2="455" stroke="#D6E4F0" stroke-width="1.5"/>   <text x="322" y="474" font-size="16" fill="#888888" text-anchor="middle">正弦位置编码波形</text> </svg>

所以需要加入位置编码：
$$
X'=X+PE
$$


其中：
$$
X\in\mathbb{R}^{B\times S\times512}
$$

$$
PE\in\mathbb{R}^{S\times512}
$$


通过广播机制：
$$
X'\in\mathbb{R}^{B\times S\times512}
$$


维度完全没有变化。

这一步只是把位置信息融入每个 Token 的向量表示。

比如：

```
X = X + positional_encoding
```

此时每个 Token 的 512 维向量既包含词语本身的信息，也包含位置信息。



Transformer 原始论文中的 **正弦位置编码（Sinusoidal Positional Encoding）** 公式：
$$
PE(pos,2i)=\sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE(pos,2i+1)=\cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$


**参数含义：**

- \(pos\)：Token 在序列中的位置索引。
- \(i\)：向量维度索引（每两个维度为一组）。
- \(d_{model}\)：模型 Embedding 维度。

**核心思想：**

1. 不同维度采用不同频率的正弦、余弦函数。
2. 低维度变化频率高，高维度变化频率低。
3. 位置编码与 Token Embedding 相加：

$$
X=Embedding+PE
$$



**补充：** 正弦位置编码具有相对位置表达能力，因为对于固定的位置偏移量 \(k\)，有：

\[ PE(pos+k) \]

可以通过线性变换由 \(PE(pos)\) 得到。这使模型能够学习不同 Token 之间的相对位置关系。





可替换为相对位置、旋转编码、卷积偏置等



Transformer 天生没有顺序感 Self-Attention 本身是完全不看顺序的。 所以 Transformer 必须通过 Positional Encoding 把位置信息加进去。

位置编码怎么加的？ 

早期 Transformer 用的是正弦/余弦函数来编码位置，每个位置有一个独特的向量。
$$
PE_{(pos,2i)}=
\sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

$$
PE_{(pos,2i+1)}=
\cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

其中：

- $pos$：Token 在序列中的位置，从 0 开始。
- $i$：维度索引，第几维。
- $d_{\text{model}}$：Embedding 的维度，比如 512。
- $2i$：偶数维度，使用 sin。
- $2i+1$：奇数维度，使用 cos。
- $10000$：控制不同维度的位置编码频率。





### 4. Self-Attention





attention answers: Given this query, how much should I focus on each key (and thus its corresponding value)?



Dot product (similarity): Compute how similar each query is to each key

对单个 query–key 对来说： $$\text{score}(q, k_i) = q^\top k_i = \sum_{j=1}^{d_k} q_j \times k_{i,j}$$

Scaling (divide by √dₖ): Prevents large dot products when dimension dk is large.Without scaling, the softmax could push values into extreme ranges, causing vanishing gradients

Softmax: Conerts those scores into weights (probabilities) that sum to 1

Weighted sum of values: Multiply those weights by the corresponding values (V) to get the final context vector.

Output Meaning: Each output vector is a blend of all values, weighted by how well the query matches each key



**核心逻辑:先算相似度,再归一化成权重,最后用权重提取信息。**


$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$




- \(Q\)：Query，查询矩阵
- \(K\)：Key，键矩阵
- \(V\)：Value，值矩阵
- \(d_k\)：Key 向量的维度
- \(QK^\top\)：计算 Query 与 Key 的相似度
- \(\sqrt{d_k}\)：缩放因子，防止点积过大
- `softmax`：将相似度转换为注意力权重
- 最后与 \(V\) 相乘，得到加权后的信息。









Self Attention 中，Q、K、V 都来自同一个输入序列：
$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
$$

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$

$$
X \in \mathbb{R}^{n \times d_{\text{model}}}
$$

$$
W_Q \in \mathbb{R}^{d_{\text{model}} \times d_k},
\quad
W_K \in \mathbb{R}^{d_{\text{model}} \times d_k},
\quad
W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}
$$

$$
Q = XW_Q \in \mathbb{R}^{n \times d_k}
$$

$$
K = XW_K \in \mathbb{R}^{n \times d_k}
$$

$$
V = XW_V \in \mathbb{R}^{n \times d_v}
$$

$$
QK^\top \in \mathbb{R}^{n \times n}
$$

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
\in \mathbb{R}^{n \times d_v}
$$

**维度含义：**

| 符号                 | 含义                       |
| -------------------- | -------------------------- |
| \(n\)                | 输入序列长度（Token 数量） |
| \(d_{\text{model}}\) | 输入 Embedding 维度        |
| \(d_k\)              | Query / Key 的维度         |
| \(d_v\)              | Value 的维度               |

注意：这里描述的是单头 Attention。对于 Self-Attention，Q、K、V 都由同一个输入 \(X\) 线性投影得到。











这是整个 Transformer 最重要的一步，也是最容易混乱的地方。

假设进入 Attention 的输入是：
$$
X\in\mathbb{R}^{B\times S\times512}
$$


我们暂时去掉 Batch 维度，只看一条句子：
$$
X\in\mathbb{R}^{3\times512}
$$


也就是三个 Token，每个 Token 有 512 个特征。

#### 为什么要生成 Q、K、V？

transformer 中，一个输入向量（比如一个词的 embedding）会通过三个线性层（就是矩阵乘法）：

Transformer 会对每个 Token 的 512 维向量分别进行三次线性变换：
$$
Q=XW_Q
$$

$$
K=XW_K
$$

$$
V=XW_V
$$

$W_Q$, $W_k$, $W_V$ 都是 可训练参数矩阵（相当于神经网络中的权重）
$$
d_k = d_v = \frac{d_{model}}{h} =\frac{512}{8}=64
$$
假设当前是一个 Attention Head：
$$
W_Q,W_K,W_V\in\mathbb{R}^{512\times64}
$$


那么：

输入 X：3 × 512，3 个 Token，每个 Token 512 维

WQ（由架构超参数决定）：512 × 64，Q（由架构超参数决定）：3 × 64

WK：512 × 64，K：3 × 64

WV：512 × 64，V：3 × 64

所以：
$$
(3\times512)(512\times64)=3\times64
$$


所以：
$$
Q,K,V\in\mathbb{R}^{3\times64}
$$


这里要理解一个关键点：

**Q、K、V 并不是把原来的 512 维向量简单切成三份，而是通过三个不同的、可学习的权重矩阵，把原始特征投影到三个不同的表示空间。**

Q、K、V 都是 64 维，但它们的含义不同：

- Q：当前 Token 想查询什么信息。
- K：当前 Token 提供什么特征用于匹配。
- V：当前 Token 真正提供什么信息。



有时候“权重”这个词会让人混淆，在 Attention 中其实有两层意思：

| 类型                           | 是否可训练 | 说明                                     |
| :----------------------------- | :--------- | :--------------------------------------- |
| 参数权重（W_Q, W_K, W_V）      | 可训练     | 类似神经网络的权重矩阵，通过反向传播学习 |
| 注意力权重（softmax 后的分布） | 不直接训练 | 由 Q、K 计算动态生成，不是固定参数       |

也就是说：

- 模型学习 如何生成合适的 Q/K/V；
- 而每次输入不同句子时，Attention 会 动态计算 注意力分布（softmax 结果）。

<svg xmlns="http://www.w3.org/2000/svg" width="1116" height="726" viewBox="0 0 1116 726" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif">   <rect x="0" y="0" width="1116" height="726" fill="#FFFFFF"/>    <!-- 标题 -->   <text x="16" y="48" font-size="30" font-weight="bold" fill="#2B2B2B">Q、K、V 分工：Q·K 决定看谁，V 决定拿到什么</text>   <text x="16" y="88" font-size="18" fill="#666">例句 ｜ 远方走来一位身穿白裙、面带微笑的少女 · 计算「女」的新表示</text>   <g><rect x="1043" y="18" width="44" height="44" rx="4" fill="#2E86C1"/><text x="1065" y="46" font-size="16" font-weight="bold" fill="#fff" text-anchor="middle">R</text></g>    <!-- Q 块 -->   <rect x="230" y="104" width="116" height="34" rx="8" fill="#DDE9FD" stroke="#AFC8EE" stroke-width="2"/>   <text x="288" y="127" font-size="20" font-weight="bold" fill="#333" text-anchor="middle">Q：女</text>   <line x1="288" y1="138" x2="288" y2="186" stroke="#7FA8D8" stroke-width="2.5"/>   <polygon points="288,192 282,182 294,182" fill="#7FA8D8"/>    <!-- 表头 -->   <text x="182" y="164" font-size="19" font-weight="bold" fill="#666" text-anchor="middle">Key</text>   <text x="278" y="164" font-size="19" font-weight="bold" fill="#666" text-anchor="middle">Q·K 打分</text>   <text x="452" y="164" font-size="19" font-weight="bold" fill="#666" text-anchor="middle">Softmax 权重</text>   <text x="653" y="164" font-size="19" font-weight="bold" fill="#666" text-anchor="middle">Value</text>    <!-- ===== 左侧 8 行 ===== -->   <!-- 词 -->   <g font-size="19" fill="#333" text-anchor="end">     <text x="150" y="222">远方</text>     <text x="150" y="272">走来</text>     <text x="150" y="325">一位</text>     <text x="150" y="377" font-weight="bold">身穿白裙</text>     <text x="150" y="430" font-weight="bold">面带微笑</text>     <text x="150" y="483">的</text>     <text x="150" y="534" font-weight="bold">少</text>     <text x="150" y="588">女</text>   </g>   <!-- K 块 -->   <g fill="#DCE9FB" stroke="#A9C6EE" stroke-width="2">     <rect x="162" y="197" width="41" height="37" rx="7"/>     <rect x="162" y="247" width="41" height="37" rx="7"/>     <rect x="162" y="300" width="41" height="37" rx="7"/>     <rect x="162" y="353" width="41" height="37" rx="7"/>     <rect x="162" y="406" width="41" height="37" rx="7"/>     <rect x="162" y="458" width="41" height="37" rx="7"/>     <rect x="162" y="510" width="41" height="37" rx="7"/>     <rect x="162" y="563" width="41" height="37" rx="7"/>   </g>   <g font-size="18" fill="#333" text-anchor="middle">     <text x="182" y="222">K</text>     <text x="182" y="272">K</text>     <text x="182" y="325">K</text>     <text x="182" y="378">K</text>     <text x="182" y="431">K</text>     <text x="182" y="483">K</text>     <text x="182" y="535">K</text>     <text x="182" y="588">K</text>   </g>   <!-- 打分数字 -->   <g font-size="20" fill="#333" text-anchor="middle">     <text x="278" y="222">1.0</text>     <text x="278" y="272">1.2</text>     <text x="278" y="325">1.4</text>     <text x="278" y="378" font-weight="bold">3.2</text>     <text x="278" y="431" font-weight="bold">3.0</text>     <text x="278" y="483">0.2</text>     <text x="278" y="535" font-weight="bold">3.4</text>     <text x="278" y="588">2.0</text>   </g>    <!-- 权重条：低权重灰占位 -->   <g fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1.5">     <rect x="365" y="208" width="47" height="24" rx="3"/>     <rect x="365" y="253" width="50" height="27" rx="3"/>     <rect x="367" y="305" width="52" height="27" rx="3"/>     <rect x="365" y="473" width="6" height="24" rx="2"/>     <rect x="365" y="568" width="52" height="25" rx="3"/>   </g>   <!-- 权重条：高权重绿 -->   <g fill="#D7E9D4" stroke="#9FC48F" stroke-width="1.8">     <rect x="367" y="360" width="128" height="22" rx="3"/>     <rect x="367" y="410" width="108" height="24" rx="3"/>     <rect x="367" y="514" width="156" height="27" rx="3"/>   </g>   <!-- 权重数字 -->   <g font-size="19" fill="#777">     <text x="425" y="225">0.03</text>     <text x="427" y="272">0.04</text>     <text x="429" y="325">0.04</text>     <text x="380" y="490">0.01</text>     <text x="427" y="586">0.08</text>   </g>   <g font-size="19" fill="#333">     <text x="505" y="377">0.26</text>     <text x="485" y="427">0.22</text>     <text x="533" y="533">0.32</text>   </g>    <!-- ===== 右侧 V 列 ===== -->   <g fill="#FDE7C8" stroke="#F0C07A" stroke-width="2">     <rect x="634" y="197" width="38" height="35" rx="7"/>     <rect x="634" y="250" width="38" height="33" rx="7"/>     <rect x="634" y="302" width="38" height="37" rx="7"/>     <rect x="634" y="354" width="38" height="37" rx="7"/>     <rect x="634" y="403" width="38" height="37" rx="7"/>     <rect x="634" y="459" width="38" height="33" rx="7"/>     <rect x="634" y="508" width="38" height="37" rx="7"/>     <rect x="634" y="563" width="38" height="37" rx="7"/>   </g>   <g font-size="18" fill="#333" text-anchor="middle">     <text x="653" y="220">V</text>     <text x="653" y="272">V</text>     <text x="653" y="325">V</text>     <text x="653" y="377">V</text>     <text x="653" y="426">V</text>     <text x="653" y="481">V</text>     <text x="653" y="531">V</text>     <text x="653" y="586">V</text>   </g>    <!-- 灰虚线箭头（低权重） -->   <g stroke="#C9C9C9" stroke-width="2" stroke-dasharray="6,6" fill="#C9C9C9">     <line x1="672" y1="216" x2="766" y2="370"/><polygon points="772,374 761,372 768,364" stroke="none"/>     <line x1="672" y1="266" x2="766" y2="382"/><polygon points="772,385 761,384 768,376" stroke="none"/>     <line x1="672" y1="319" x2="766" y2="393"/><polygon points="772,396 761,395 768,387" stroke="none"/>     <line x1="672" y1="477" x2="766" y2="427"/><polygon points="772,424 761,422 768,432" stroke="none"/>     <line x1="672" y1="582" x2="766" y2="441"/><polygon points="772,438 761,436 768,446" stroke="none"/>   </g>   <!-- 绿实线箭头（高权重） -->   <g stroke="#7FB069" stroke-width="2.8" fill="#7FB069">     <line x1="672" y1="371" x2="766" y2="388"/><polygon points="772,390 761,384 763,395" stroke="none"/>     <line x1="672" y1="424" x2="766" y2="418"/><polygon points="772,417 761,412 762,423" stroke="none"/>     <line x1="672" y1="528" x2="766" y2="438"/><polygon points="772,435 761,432 765,443" stroke="none"/>   </g>    <!-- 加权求和块 -->   <rect x="774" y="360" width="125" height="88" rx="10" fill="#FFE6CC" stroke="#F0B95A" stroke-width="2"/>   <text x="836" y="411" font-size="21" font-weight="bold" fill="#333" text-anchor="middle">加权求和 Σ</text>    <!-- 求和 → 紫块 -->   <line x1="899" y1="404" x2="934" y2="404" stroke="#333" stroke-width="2.5"/>   <polygon points="940,404 930,398 930,410" fill="#333"/>    <!-- 紫块：新表示 -->   <rect x="940" y="355" width="152" height="115" rx="12" fill="#DED5E2" stroke="#B9AEC4" stroke-width="2"/>   <text x="1016" y="400" font-size="19" font-weight="bold" fill="#333" text-anchor="middle">「女」的新表示</text>   <text x="1016" y="433" font-size="18" fill="#333" text-anchor="middle">白裙·微笑·少 占大头</text>    <!-- 底部 -->   <text x="16" y="650" font-size="22" font-weight="bold" fill="#2B2B2B">Q·K 只决定「看谁、看多少」，真正搬进新表示的是 V</text>   <text x="16" y="680" font-size="15" fill="#999">打分与权重为示意值</text>   <text x="1100" y="690" font-size="16" fill="#888" text-anchor="end">卡码笔记：https://notes.kamacoder.com/</text> </svg>

#### Attention Score 的维度变化

公式：
$$
Attention(Q,K,V)= softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$


先看：
$$
Q\in\mathbb{R}^{3\times64}
$$

$$
K^T\in\mathbb{R}^{64\times3}
$$

#### （1）计算$QK^T$ (得到每对 Token 之间的相似度分数)

直觉是这样的:两个向量越"相似",它们的内积(点积)就越大。比如两个向量 [1, 0] 和 [1, 0] 完全一样,内积是 1;两个向量 [1, 0] 和 [0, 1] 完全正交,内积是 0。
$$
\text{score}(i,j)=q_i \cdot k_j^\top
$$
把所有 Token 两两都算一遍,就是矩阵乘法$QK^T$。

相乘：
$$
QK^T\in\mathbb{R}^{3\times3}
$$


为什么是 3×3？

因为：

- 行：当前正在计算注意力的 Token。
- 列：它可以关注的 Token。

它代表：

3 个 Query Token 分别对 3 个 Key Token 计算注意力权重。

**为什么 K 要转置?**

Q 和 K 都是 n × d 的矩阵(n 个 Token,每个 d 维),形状一样没法直接相乘。把 K 转置成 d × n,Q × K^T 的结果就是 **n × n 的分数矩阵**,每一格刚好对应一对 Token 的相似度。

在我们的例子里,Q 是 3×2,K^T 是 2×3,结果是 **3×3 的分数矩阵**,每一格表示"**行 Token 对列 Token 的关注程度**"。

手算一下:

|        | 我   | 爱   | 你    |
| :----- | :--- | :--- | :---- |
| **我** | 1    | 0    | 1     |
| **爱** | 0    | 1    | 1     |
| **你** | 1    | 1    | **2** |

第一行第一列是 1,代表"我"对"我"的相似度是 1。第三行第三列是 **2**,代表"你"对自己的相似度最高——很合理,一个 Token 和自己当然最像。

Q @ Kᵀ 得到 (L, L)，第 i 行是第 i 个词对所有词的相关性



**Attention Score 矩阵**

3 个 Query 分别与 3 个 Key 计算相似度

Q₁ K₁

Q₂ K₂

Q₃ K₃

3 × 3

每一行经过 Softmax 后，得到该 Token 对所有位置的注意力权重





这里发生了一次非常重要的维度变化：
$$
[3,64]\times[64,3]\rightarrow[3,3]
$$


从特征维度 64，转变成了 Token 与 Token 之间的关系矩阵 3×3。

#### （2）缩放：除以$\sqrt{d_k}$ (防止分数过大导致梯度消失)

除以根号 d 是为了防止维度高时分数过大,导致 Softmax 饱和、梯度消失

然后除以：
$$
\sqrt{d_k}=\sqrt{64}=8
$$
上一步得到的分数,可能会非常大——尤其是当向量维度 d_k 很高的时候。

来看个例子,假设两个 64 维的向量,每个分量都是随机数,它们的内积期望值大概是 **64 倍**于 1 维的情况。分数越大,Softmax 之后的分布就越"尖锐":最大的那个接近 1,其他的接近 0。

这会导致什么?Softmax 进入饱和区,梯度接近 0,模型根本学不动。

**为什么是除以√d_k,而不是 d_k?**

假设 Q 和 K 的每个分量都是均值为 0、方差为 1 的随机变量,那么它们的内积(d_k 个分量相乘再相加)的方差就是 d_k。除以 √d_k 之后,方差变回 1,分数的分布就稳定了。

我们的例子里 d_k = 2,√2 ≈ 1.41,缩放后:

|        | 我   | 爱   | 你       |
| :----- | :--- | :--- | :------- |
| **我** | 0.71 | 0    | 0.71     |
| **爱** | 0    | 0.71 | 0.71     |
| **你** | 0.71 | 0.71 | **1.41** |

分数被"压平"了一些,Softmax 就不会那么极端。



#### （3）Softmax 归一化 (把分数变成概率权重,每行和为 1)

Softmax 把分数变成概率,保证每行和为 1,这样每个 Token 都按权重聚合全局信息。

现在的分数还是普通数字,有正有负,我们需要把它们变成**概率**——非负,且每行加起来等于 1。

再经过 Softmax：
$$
\text{softmax}(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

$$
A=softmax\left(\frac{QK^T}{8}\right)
$$


维度不变：
$$
A\in\mathbb{R}^{3\times3}
$$



#### （4）Attention Score 加权求和 Value (用权重对 V 做加权平均,得到最终输出)

现在：
$$
A\in\mathbb{R}^{3\times3}
$$

$$
 V\in\mathbb{R}^{3\times64}
$$


相乘：
$$
Z=AV
$$

$$
(3\times3)(3\times64)=3\times64
$$


所以：
$$
Z\in\mathbb{R}^{3\times64}
$$


这里非常值得理解：

之前的 3×3 表示每个 Token 对其他 Token 的关注程度。

现在乘上 V，相当于按照这些关注权重，把其他 Token 的 Value 向量加权组合起来。

因此，每个 Token 最终得到一个新的 64 维表示。

它不再只是自己的信息，还融合了其他 Token 的信息。





### 5. Multi-Head Self-Attention



从多个“角度”捕捉不同的语义关系，比如语法关系、主谓宾关系、上下文依赖等。

多头 Attention：通过不同的线性投影，让不同 Head 在不同表示子空间中学习注意力关系，最后将结果拼接concat并投影回原始维度。

**注意一个容易混淆的地方：** 多头不是把输入切成 8 份，而是通过 8 组不同的 Q、K、V 投影矩阵，分别计算 8 组注意力结果。



$$
\operatorname{MultiHead}(Q,K,V)
=
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)W_O
$$

$$
\operatorname{head}_i
=
\operatorname{Attention}(QW_i^Q,KW_i^K,VW_i^V)
$$

$$
\operatorname{Attention}(Q_i,K_i,V_i)
=
\operatorname{softmax}
\left(
\frac{Q_iK_i^\top}{\sqrt{d_k}}
\right)V_i
$$



假设输入为：
$$
X \in \mathbb{R}^{n \times d_{\text{model}}}
$$
其中有 \(h\) 个注意力头，每个头的维度为 \(d_k\) 和 \(d_v\)。

**每个 Head 的投影矩阵：**
$$
W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}
$$

$$
W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}
$$

$$
W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}
$$

**每个 Head 的计算结果：**
$$
Q_i = XW_i^Q \in \mathbb{R}^{n \times d_k}
$$

$$
K_i = XW_i^K \in \mathbb{R}^{n \times d_k}
$$

$$
V_i = XW_i^V \in \mathbb{R}^{n \times d_v}
$$

$$
\operatorname{head}_i \in \mathbb{R}^{n \times d_v}
$$

**Concat 与输出投影：**
$$
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)
\in \mathbb{R}^{n \times (h \cdot d_v)}
$$

$$
W_O \in \mathbb{R}^{(h \cdot d_v) \times d_{\text{model}}}
$$

$$
\operatorname{MultiHead}(Q,K,V)
\in \mathbb{R}^{n \times d_{\text{model}}}
$$

通常采用：

$$
d_k=d_v=\frac{d_{\text{model}}}{h}
$$


例如：

假设：

- \(d_{\text{model}}=512\)
- \(h=8\)
- 每个 Head 的维度为 \(64\)





Multi-Head Attention 就是把 QKV 复制多份，每份独立算注意力，每份学不同的关系模式。 

在训练过程中，不同的头自然学会了关注不同的关系模 式。





每个"头"(Head)都有自己独立的 W_Q、W_K、W_V 权重矩阵,经过训练后,不同的头自然会学到不同类型的关注模式:

- 有的头专门捕捉**短距离的语法依赖**(比如"主谓宾")
- 有的头专门处理**指代关系**("它"指向谁)
- 有的头关注**位置信息**(相邻词之间的关系)
- 有的头捕捉**长距离依赖**(句首和句尾的关联)

这些头并行运算,最后把结果拼在一起,就能让模型同时"从多个角度"理解这句话。

先计算 QKᵀ 得到 Attention Score，再经过 Softmax，最后乘 V，得到每个 Head 的输出，最后concat合并 Heads。

维度是怎么拆分的?

多头 Attention 总计算量和单头基本持平

以 d_model = 512、h = 8 个头为例:

单头 Attention 中,Q、K、V 都是 512 维。 多头 Attention 里,每个头只用 **512 ÷ 8 = 64 维**。

也就是说,不是"用 8 个完整的 Attention 再加起来",而是**把 512 维切成 8 份,每个头负责其中一份**:

```
原始 Q(n × 512)→ 切分成 8 个 Q_i(n × 64)
原始 K(n × 512)→ 切分成 8 个 K_i(n × 64)
原始 V(n × 512)→ 切分成 8 个 V_i(n × 64)
```

每个头在自己的 64 维子空间里做完整的 Attention 计算,输出也是 n × 64。

Multi-Head Attention 把特征维度拆成 h 份,每个头在自己的子空间里独立计算 Attention。不同的头学到不同的关注模式,最后把所有头的输出拼接起来,再用一个输出投影矩阵融合。这样在计算量不变的前提下,模型可以同时从多个角度理解句子

**为什么要拆维度,而不是让每个头都用完整的 512 维?**

如果每个头都用 512 维,8 个头的计算量就是单头的 8 倍,显存和计算成本都承受不了。拆维度是一个工程权衡:在计算量不变的前提下,用多个低维子空间去学习不同的关系模式。

如果让每个头都用完整的 d_model 维,8 个头的计算量就是单头的 8 倍。拆维度是一个工程权衡:每个头只用 d_model / h 维,总计算量和单头基本一样,但可以学习多种不同的关注模式。实际项目里,头数 h 一般是 8 或 16,再多收益就不明显了



#### 第一步:线性投影

输入 X(n × 512)分别乘以三个权重矩阵 W_Q、W_K、W_V,得到 Q、K、V,形状都是 n × 512。

#### 第二步:拆分成 h 个头

把 Q、K、V 沿着特征维度切成 h 份。以 h = 8 为例:

- Q(n × 512)→ 8 个 Q_i(n × 64)
- K(n × 512)→ 8 个 K_i(n × 64)
- V(n × 512)→ 8 个 V_i(n × 64)

#### 第三步:并行计算 Attention

每个头独立计算:
$$
head_i = \mathrm{Attention}(Q_i, K_i, V_i) = \mathrm{softmax}\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right)V_i
$$


8 个头并行运算,每个头输出一个 n × 64 的矩阵。

#### 第四步:拼接

把 8 个头的输出横向拼接:
$$
\mathrm{Concat}(head_1, head_2, \dots, head_8) \rightarrow n \times 512
$$


#### 第五步:输出投影

拼接之后还要再乘一个 W_O(512 × 512)的输出投影矩阵:
$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(head_1, \dots, head_h) \cdot W^O
$$


**为什么拼接之后还要乘 W_O?**

因为 8 个头各自在自己的子空间里理解信息,拼在一起之后,需要 W_O 把这些信息**重新整合、混合**,让不同头学到的东西互相"对话",输出一个统一的表示。

如果没有 W_O,8 个头就是 8 个独立的通道,彼此之间没有交互,信息就浪费了。

| 步骤 | 操作           | 输入                        | 输出                        | 目的             |
| :--- | :------------- | :-------------------------- | :-------------------------- | :--------------- |
| ①    | 线性投影       | X(n × d_model)              | Q, K, V(n × d_model)        | 生成 Q、K、V     |
| ②    | 维度拆分       | Q, K, V(n × d_model)        | h 个 Q_i, K_i, V_i(n × d_k) | 分配给 h 个头    |
| ③    | 并行 Attention | h 个 Q_i, K_i, V_i(n × d_k) | h 个 head_i(n × d_k)        | 每个头独立计算   |
| ④    | 拼接           | h 个 head_i(n × d_k)        | Concat(n × d_model)         | 合并所有头的输出 |
| ⑤    | 输出投影       | Concat(n × d_model)         | 输出(n × d_model)           | 融合不同头的信息 |

输入是 n × 512，输出还是 n × 512，维度没有变化，但每个 Token 的向量里已经融合了来自多个视角的上下文信息。

<svg xmlns="http://www.w3.org/2000/svg" width="1298" height="872" viewBox="0 0 2600 1800" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif">   <rect x="0" y="0" width="1298" height="872" fill="#FFFFFF"/>    <!-- 标题 -->   <text x="20" y="58" font-size="32" font-weight="bold" fill="#2B2B2B">维度拆分：512 维切成 8 份，8 个视角，计算量不变</text>   <text x="20" y="102" font-size="19" fill="#555">d_model = 512，h = 8，每个头 d_k = 512 / 8 = 64</text>   <g><rect x="1238" y="20" width="44" height="44" rx="4" fill="#2E86C1"/><text x="1260" y="48" font-size="16" font-weight="bold" fill="#fff" text-anchor="middle">R</text></g>    <!-- ① 输入 X -->   <text x="20" y="168" font-size="20" font-weight="bold" fill="#333">① 输入 X（n × 512）</text>   <rect x="16" y="181" width="798" height="54" rx="8" fill="#FFF3CC" stroke="#EBD38A" stroke-width="2"/>   <text x="415" y="215" font-size="22" fill="#333" text-anchor="middle">X</text>   <line x1="415" y1="235" x2="415" y2="288" stroke="#555" stroke-width="2"/>   <polygon points="415,293 409,283 421,283" fill="#555"/>    <!-- ② 乘 W_Q 得 Q -->   <text x="20" y="280" font-size="20" font-weight="bold" fill="#333">② 乘 W_Q 得到 Q（K、V 同理）</text>   <rect x="16" y="293" width="875" height="53" rx="8" fill="#DAEAFB" stroke="#B9CFEA" stroke-width="2"/>   <text x="453" y="326" font-size="22" fill="#333" text-anchor="middle">Q</text>    <!-- ③ 切成8段 -->   <text x="20" y="392" font-size="20" font-weight="bold" fill="#333">③ 沿特征维切成 8 段，每段 64 维，各自做 Attention</text>    <!-- 头行 -->   <g font-size="18" fill="#333" text-anchor="middle">     <rect x="20" y="404" width="95" height="61" rx="8" fill="#D6E9D3" stroke="#9FC48F" stroke-width="2"/><text x="67" y="441">头1</text>     <rect x="117" y="404" width="99" height="61" rx="8" fill="#D6E9D3" stroke="#9FC48F" stroke-width="2"/><text x="166" y="441">头2</text>     <rect x="217" y="404" width="99" height="61" rx="8" fill="#D6E9D3" stroke="#9FC48F" stroke-width="2"/><text x="266" y="441">头3</text>     <rect x="318" y="404" width="98" height="61" rx="8" fill="#F6F6F6" stroke="#D9D9D9" stroke-width="2"/><text x="367" y="441">头4</text>     <rect x="419" y="404" width="98" height="61" rx="8" fill="#F6F6F6" stroke="#D9D9D9" stroke-width="2"/><text x="468" y="441">头5</text>     <rect x="520" y="404" width="98" height="61" rx="8" fill="#F6F6F6" stroke="#D9D9D9" stroke-width="2"/><text x="569" y="441">头6</text>     <rect x="621" y="404" width="98" height="61" rx="8" fill="#F6F6F6" stroke="#D9D9D9" stroke-width="2"/><text x="670" y="441">头7</text>     <rect x="721" y="404" width="98" height="61" rx="8" fill="#F6F6F6" stroke="#D9D9D9" stroke-width="2"/><text x="770" y="441">头8</text>   </g>    <!-- 头到64行箭头：前3绿色实线，后5灰色虚线 -->   <g stroke="#7FB069" stroke-width="2.5" fill="#7FB069">     <line x1="67" y1="465" x2="67" y2="485"/><polygon points="67,490 61,480 73,480"/>     <line x1="166" y1="465" x2="166" y2="485"/><polygon points="166,490 160,480 172,480"/>     <line x1="266" y1="465" x2="266" y2="485"/><polygon points="266,490 260,480 272,480"/>   </g>   <g stroke="#BBB" stroke-width="2" stroke-dasharray="6,6" fill="#BBB">     <line x1="367" y1="465" x2="367" y2="485"/><polygon points="367,490 361,480 373,480" stroke="none"/>     <line x1="468" y1="465" x2="468" y2="485"/><polygon points="468,490 462,480 474,480" stroke="none"/>     <line x1="569" y1="465" x2="569" y2="485"/><polygon points="569,490 563,480 575,480" stroke="none"/>     <line x1="670" y1="465" x2="670" y2="485"/><polygon points="670,490 664,480 676,480" stroke="none"/>     <line x1="770" y1="465" x2="770" y2="485"/><polygon points="770,490 764,480 776,480" stroke="none"/>   </g>    <!-- 64 行 -->   <g font-size="18" fill="#333" text-anchor="middle">     <rect x="20" y="490" width="94" height="65" rx="8" fill="#DED5E2" stroke="#C4B6CE" stroke-width="2"/><text x="67" y="528">64</text>     <rect x="117" y="490" width="98" height="65" rx="8" fill="#DED5E2" stroke="#C4B6CE" stroke-width="2"/><text x="166" y="528">64</text>     <rect x="218" y="490" width="98" height="65" rx="8" fill="#DED5E2" stroke="#C4B6CE" stroke-width="2"/><text x="267" y="528">64</text>     <rect x="319" y="490" width="97" height="65" rx="8" fill="#F5F5F5" stroke="#D9D9D9" stroke-width="2"/><text x="367" y="528">64</text>     <rect x="419" y="490" width="98" height="65" rx="8" fill="#F5F5F5" stroke="#D9D9D9" stroke-width="2"/><text x="468" y="528">64</text>     <rect x="520" y="490" width="98" height="65" rx="8" fill="#F5F5F5" stroke="#D9D9D9" stroke-width="2"/><text x="569" y="528">64</text>     <rect x="620" y="490" width="98" height="65" rx="8" fill="#F5F5F5" stroke="#D9D9D9" stroke-width="2"/><text x="669" y="528">64</text>     <rect x="721" y="490" width="98" height="65" rx="8" fill="#F5F5F5" stroke="#D9D9D9" stroke-width="2"/><text x="770" y="528">64</text>   </g>    <!-- ④ Concat -->   <text x="20" y="598" font-size="20" font-weight="bold" fill="#333">④ 8 段输出首尾拼接，回到 512 维</text>   <rect x="16" y="611" width="799" height="54" rx="8" fill="#FDE6D0" stroke="#E8B96A" stroke-width="2"/>   <text x="415" y="645" font-size="21" fill="#333" text-anchor="middle">Concat（n × 512）</text>   <line x1="415" y1="665" x2="415" y2="690" stroke="#555" stroke-width="2"/>   <polygon points="415,695 409,685 421,685" fill="#555"/>    <!-- ⑤ 输出 -->   <rect x="166" y="695" width="499" height="55" rx="8" fill="#DED5E2" stroke="#B9AEC4" stroke-width="2"/>   <text x="415" y="729" font-size="20" fill="#333" text-anchor="middle">⑤ × W_O → 输出（n × 512）</text>    <!-- 右侧灰框 -->   <rect x="930" y="241" width="356" height="90" rx="10" fill="#F5F5F5" stroke="#D8D8D8" stroke-width="1.8"/>   <text x="1108" y="282" font-size="19" fill="#333" text-anchor="middle">单头：1 次 512 维点积</text>   <text x="1108" y="312" font-size="19" fill="#333" text-anchor="middle">= 512 次乘法</text>    <!-- 右侧绿框 -->   <rect x="930" y="365" width="356" height="91" rx="10" fill="#D6E4D6" stroke="#8FC48F" stroke-width="2"/>   <text x="1108" y="406" font-size="19" fill="#333" text-anchor="middle">8 头：8 次 64 维点积</text>   <text x="1108" y="436" font-size="19" fill="#333" text-anchor="middle">= 8 × 64 = 512 次乘法</text>    <text x="930" y="506" font-size="17" fill="#777">每对 Token 的打分成本相同</text>   <text x="930" y="532" font-size="17" fill="#777">多出来的只有 8 份小的 n×n 权重矩阵</text>    <!-- 底部总结 -->   <text x="649" y="818" font-size="24" font-weight="bold" fill="#333" text-anchor="middle">拆分而不是复制 → 8 个视角，总计算量和单头基本持平</text> </svg>

训练完之后,可以把每个头的注意力权重矩阵可视化,看看它们分别在关注什么。

研究发现,不同的头确实学到了不同的模式:

- 有的头关注**局部窗口**(比如前后 3 个词),类似 n-gram 模型
- 有的头关注**句法结构**(比如动词和它的宾语)
- 有的头关注**长距离依赖**(比如句首和句尾的对应关系)
- 有的头学到了**位置信息**(相邻位置的权重更高)

**多头不是"多个模型投票",而是"多个角度观察"。**每个头在自己的子空间里学一种模式,最后通过 W_O 融合,形成一个综合的理解。







现在我们终于能理解为什么要有多个 Head 了。

刚刚只计算了一个 Head：
$$
Z_1\in\mathbb{R}^{3\times64}
$$


但 Transformer Base 使用 8 个 Head。

每个 Head 都有自己独立的：
$$
W_Q^{(i)},W_K^{(i)},W_V^{(i)}
$$


因此，8 个 Head 分别计算：
$$
Z_1,Z_2,\ldots,Z_8
$$


每一个都是：
$$
Z_i\in\mathbb{R}^{3\times64}
$$


#### 5.1 Concat：拼接

将 8 个 Head 的结果沿着最后一个特征维度拼接：
$$
Concat(Z_1,\ldots,Z_8)
$$


维度：
$$
[3,64]\times8 \rightarrow[3,512]
$$


8 个 Head 的输出

**Head** 1.  ...head 8

3×64 ... 3×64

Concat 3 × 512

(8 × 64 = 512)



这里是沿着特征维度拼接，不是沿着 Token 维度拼接。

所以 Token 数量依然是 3。

#### 5.2 Output Projection：Wo

拼接以后，还要通过一个线性变换：
$$
MultiHead(Q,K,V)=Concat(Z_1,\ldots,Z_8)W_O
$$


其中：
$$
W_O\in\mathbb{R}^{512\times512}
$$


所以：
$$
[3,512]\times[512,512] \rightarrow[3,512]
$$


最终：
$$
MultiHeadOutput\in\mathbb{R}^{3\times512}
$$


为什么还要有 Wo？

因为 Concat 只是把各个 Head 的结果放在一起，而 Wo 是一个可学习的线性投影，可以对不同 Head 的特征进行混合和重新组合。

**所以 Multi-Head Attention 的输入和输出维度都是 512，中间每个 Head 的维度是 64。**

这也是为什么 Attention 可以接在 Transformer 的下一层，而不需要改变整个网络的隐藏维度。



### 6. Residual + LayerNorm

残差连接可以防止梯度消失,LayerNorm 可以加速收敛

现在 Multi-Head Attention 的输出：
$$
Z\in\mathbb{R}^{3\times512}
$$


原始输入：
$$
X\in\mathbb{R}^{3\times512}
$$


残差连接：
$$
Y=LayerNorm(X+Z)
$$


维度：
$$
[3,512]+[3,512]\rightarrow[3,512]
$$


这里没有任何维度变化。

为什么一定要保持相同维度？

因为残差连接需要两个张量能够逐元素相加。

这也解释了一个设计选择：

Attention 虽然在内部把 512 投影成了 64，再通过多头拼接恢复成 512，但最终必须回到 512，才能与原始输入做残差相加。



Residual

- 深层网络训练时，容易梯度爆炸/消失。
- 残差让每层学的是“微调”而非“重构”；LayerNorm 稳定训练。
- 如果去掉这两个，Transformer **根本训练不起来**。

保留原始特征，防止梯度消失，稳定深层训练。



LayerNorm

让训练过程更稳定、更快收敛



层数一多,训练就容易崩

问题1:梯度消失 反向传播时,梯度要从输出层一路传回输入层。每经过一层,梯度都要乘一次这一层的导数。如果导数 小于 1,梯度就会越乘越小,最终趋近于 0。 梯度消失的后果:前面几层的参数几乎不更新,模型学不到东西。 

问题2:数值爆炸 每一层的输出,都是上一层输出的变换结果。如果变换的数值范围越来越大,后面的层就会收到极大或 极小的输入,激活函数进入饱和区,梯度又消失了。 数值爆炸的后果:激活值分布不稳定,模型训练不稳定甚至崩溃。 残差连接和 LayerNorm 的存在,就是专门为了解决这两个问题的。

#### Residual

防止梯度消失

每一层都在对输入做变换,如果变换出了问题(比如梯度消失),后面的层就完全 收不到有效信息了。 

残差连接的解法非常直接:把输入直接加到输出上,绕过中间的变换。 

输出 = F(x) + x

其中 F(x) 是这一层学到的变换(比如 Self-Attention 的结果),x 是这层的原始输入。

好处1:梯度可以直接回流 

反向传播时,梯度不再只能穿过 F(x) 这条路,还能沿着 x 这条捷径直接流回去。 
$$
\frac{\partial 输出}{\partial x}=\frac{\partial F(x)}{\partial x}+1
$$
注意右边那个"+1"——这意味着梯度至少有一条路能畅通无阻地传回去,就算 F(x) 这条路梯度消失了, 信息也不会断。 

好处2:层可以学"修正量"而不是"全量" 

没有残差时,每一层都要从零学一个全新的变换,压力很大。 

加了残差后,这一层只需要学:在上一层输 出的基础上,还需要修正哪里? 

如果这一层学不到什么有用的东西,F(x) 可以趋近于 0,输出就约等于输入 x,相当于这一层"跳过"了,不 会破坏前面层学到的信息。



#### LayerNorm

防止数值爆炸,让输出分布稳定。

LayerNorm:把数值拉回合理范围 

残差连接解决了梯度流动的问题,但还有另一个隐患:数值爆炸。 

把 F(x) 和 x 加在一起之后,数值的范围可能变得很大、很不均匀。进入下一层时,有些维度的值极大, 有些极小,模型很难稳定地学习。 

LayerNorm 就是做这件事的:把每个 Token 的向量重新规范化,让它的均值为 0、方差为 1。 
$$
\mathrm{LayerNorm}(x)=\frac{x-\mu}{\sigma}\cdot\gamma+\beta
$$

μ ：特征均值

σ 2 : 特征方差

μ 和 σ 是这个向量自身的均值和标准差 

γ 和 β 是可学习的缩放和偏移参数,让模型可以自己决定"规范到什么程度" 

核心逻辑:LayerNorm 把每层的输出拉回均值 0、方差 1 附近,防止数值爆炸,让后续计算更稳定。

Layer Normalization（LayerNorm）公式：

**1. 计算均值**

\[ \mu=\frac{1}{d}\sum_{i=1}^{d}x_i \]

**2. 计算方差**

\[ \sigma^2=\frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2 \]

**3. 标准化**

\[ \hat{x}_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}} \]

**4. 可学习的缩放与平移**

\[ \boxed{y_i=\gamma_i\hat{x}_i+\beta_i} \]

合并写成：

\[ \boxed{ \operatorname{LayerNorm}(x)= \gamma\odot \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} +\beta } \]

其中：

- \(d\)：归一化维度（通常是隐藏层维度 \(d_{\text{model}}\)）。
- \(\mu\)：均值。
- \(\sigma^2\)：方差。
- \(\epsilon\)：防止分母为零的极小常数。
- \(\gamma\)：可学习的缩放参数（Scale）。
- \(\beta\)：可学习的偏移参数（Shift）。

**Transformer 中的关键点：** LayerNorm 通常对每个 Token 的隐藏维度进行归一化，而不是在 Batch 维度上归一化。



### 7. Feed Forward Network

- 很多时候大家觉得它只是“多余的两层 MLP”，但其实它：
  - 引入非线性；
  - 提升模型容量；
  - 为每个 token 提供独立的特征变换。
- 在实践中，FFN 的参数量甚至占 Transformer 的大头。
- 在注意力后进行局部非线性变换，增强表达能力。

Self-Attention 是线性的,FFN 补上非线性能力,让模型能学到更复杂的特征。

Attention 负责 Token 之间的信息交互。

FFN 则负责每个 Token 内部自己的特征进一步变换。

原始 Transformer 的 FFN 是两层线性层，中间使用 ReLU：
$$
FFN(x)=max(0,xW_1+b_1)W_2+b_2
$$


参数维度：
$$
W_1\in\mathbb{R}^{512\times2048}
$$

$$
W_2\in\mathbb{R}^{2048\times512}
$$


#### 7.1 第一层 Linear：升维

$$
[3,512]\times[512,2048]
$$



得到：
$$
 [3,2048] 
$$


也就是每个 Token 的特征从 512 维扩展到了 2048 维。

#### 7.2 ReLU

$$
ReLU(X)=max(0,X)
$$



维度不变：
$$
[3,2048]\rightarrow[3,2048]
$$


#### 7.3 第二层 Linear：降维

$$
[3,2048]\times[2048,512]
$$



得到：
$$
[3,512]
$$

为什么先升维再降维？

Self-Attention 做的是线性组合——把不同 Token 的 Value 向量加权求和,本质上是线性变换。线性变 换叠加再多层,表达能力还是有限的。 

FFN 中间插入了激活函数,带来了非线性。先升维,是为了在更高维的空间里让激活函数"发挥作 用"——高维空间里,非线性能捕捉到更复杂的特征组合。再降维,把提取到的信息压缩回原来的维度, 传给下一层。

你可以把它理解为：

- 512 维是 Transformer 各层之间统一使用的表示空间。
- 2048 维给 FFN 提供了更宽的中间特征空间。
- 两层线性变换加上非线性激活，让模型能够学习更复杂的特征变换。
- 最后恢复到 512 维，以便残差连接。

注意，FFN 是对每个位置独立使用同一组权重的。

例如：

Linear 默认作用在最后一个维度上。FFN 对每个 Token 独立地进行特征变换。

```
# x: [B, S, 512]

x = linear1(x)  # [B, S, 2048]
x = relu(x)     # [B, S, 2048]
x = linear2(x)  # [B, S, 512]
```

这里没有把 3 个 Token 混在一起。

这与 Attention 有本质区别：

- Attention：不同 Token 之间发生信息交互。
- FFN：每个 Token 独立进行特征变换。

FFN 是对每个 Token 独立计算的,不同 Token 之间不共享中间结果。

Self-Attention 让所有 Token 互相"看",FFN 让每个 Token 自己"想"

|          | Self-Attention     | FFN                   |
| :------- | :----------------- | :-------------------- |
| 处理方式 | Token 之间互相交互 | 每个 Token 独立处理   |
| 变换类型 | 线性(加权求和)     | 非线性(含激活函数)    |
| 作用     | 聚合上下文信息     | 深化单个 Token 的表示 |
| 参数量   | W_Q, W_K, W_V, W_O | W_1, W_2              |

两者一个负责"横向"(Token 间)的信息交流，一个负责"纵向"(特征维度)的深度加工，缺一不可。

然后再经过一次残差连接和 LayerNorm：
$$
Output=LayerNorm(Y+FFN(Y))
$$


最终仍然是：
$$
[3,512]
$$


这就是一个 Encoder Layer 的完整维度变化。



最终输出 X'',形状和输入 X 完全一致:n × d_model。 这是 Transformer 能"堆深"的关键:输入和输出维度不变,可以把很多层 Block 串联起来,一层接一层,最 终形成深层网络。



#### Encoder 数据流

B=2、S=3、d_model=512、h=8、d_ff=2048

**1**

**Token IDs**

[2, 3]

**2**

**Embedding + Positional Encoding**

[2, 3, 512]

**3**

**Linear Projection → Q / K / V**

各 [2, 8, 3, 64]

**4**

**QKᵀ → Softmax**

[2, 8, 3, 3]

**5**

**Attention × V**

[2, 8, 3, 64]

**6**

**Concat + Wo**

[2, 3, 512]

**7**

**Residual + LayerNorm**

[2, 3, 512]

**8**

**FFN: 512 → 2048 → 512**

[2, 3, 512]

**9**

**Residual + LayerNorm**

[2, 3, 512]



```
[B, S, d_model]
```

对于 Multi-Head Attention，通常会把 Head 维度显式拆出来：

```
[B, S, 512]    
↓ Linear
[B, S, 512]    
↓ reshape
[B, S, 8, 64]    
↓ transpose
[B, 8, S, 64]
```

然后：

```
Q @ K.transpose(-2, -1)
```

得到：

```
[B, 8, S, S]
```

再乘 V：

```
attention_weights @ V
```

得到：

```
[B, 8, S, 64]
```

最后：

```
transpose  
↓
[B, S, 8, 64]

reshape    
↓
[B, S, 512]
```

这就是你在代码里经常看到的：

```
x = x.view(batch_size, seq_len, num_heads, d_k)
x = x.transpose(1, 2)
```

为什么要 transpose？

因为矩阵计算时，希望每个 Head 独立计算 Attention。

所以要把 Head 维度放到前面，形成：

```
[batch_size, heads, seq_len, d_k]
```

最后把 Head 合并：

```
output = output.transpose(1, 2)
output = output.reshape(batch_size, seq_len, d_model)
```

重新得到：

```
[batch_size, seq_len, d_model]
```





## Decoder

### Masked Multi-Head Self-Attention

假设 Decoder 当前输入长度为 4：
$$
X_{dec}\in\mathbb{R}^{B\times4\times512}
$$


它生成 Q、K、V：
$$
Q,K,V\in\mathbb{R}^{B\times8\times4\times64}
$$


计算：
$$
QK^T\rightarrow[B,8,4,4]
$$


这里通过 Causal Mask 屏蔽未来位置，保证当前位置不能看到后面的 Token。

维度不变。

### Cross-Attention

Q 来自Decoder，K、V 来自Encoder。

**为什么 Decoder 需要 Cross-Attention？**跨序列信息交互

典型场景是 Encoder-Decoder 架构，例如机器翻译。

假设：

- Encoder 输入：`I love machine learning`
- Decoder 正在生成：`我 喜欢 ...`

Decoder 需要知道源语言句子的语义，才能生成对应的中文。

这时：

1. Encoder 通过 Self-Attention 理解英文句子。
2. Encoder 输出整段英文的上下文表示。
3. Decoder 通过 Masked Self-Attention 理解已经生成的中文内容。
4. Decoder 通过 Cross-Attention 查询 Encoder 输出，获取英文句子中的相关信息。
5. 最后经过 FFN 等模块预测下一个 Token。



Cross-Attention 的作用可以概括为：

**让一个序列的表示，能够有选择地读取另一个序列的信息。**



公式里的 \(n_q\)、\(n_k\) 是序列长度，\(d_k\)、\(d_v\) 是特征维度。

它们不是固定相等的



这个地方特别重要。

假设：

- Encoder 输入长度为 3。
- Decoder 输入长度为 4。

Encoder 输出：
$$
H_{enc}\in\mathbb{R}^{B\times3\times512}
$$


Decoder 当前输出：
$$
H_{dec}\in\mathbb{R}^{B\times4\times512}
$$


Cross-Attention 中：
$$
Q=H_{dec}W_Q
$$

$$
K=H_{enc}W_K
$$

$$
V=H_{enc}W_V
$$


所以：
$$
Q\in\mathbb{R}^{B\times8\times4\times64}
$$

$$
K,V\in\mathbb{R}^{B\times8\times3\times64}
$$


计算：
$$
QK^T\rightarrow[B,8,4,3]
$$


为什么不是 4×4，而是 4×3？

因为：

- 4 行：Decoder 的 4 个位置发起 Query。
- 3 列：Encoder 的 3 个位置提供 Key。

Decoder 的每个位置，都可以查询 Encoder 输入句子中的信息。

这就是 Cross-Attention 与 Self-Attention 在维度上的一个重要区别。



### 最终 Linear + Softmax

Decoder 最后一层输出：
$$
H\in\mathbb{R}^{B\times T\times512}
$$


假设目标词表大小为 30000：
$$
W_{vocab}\in\mathbb{R}^{512\times30000}
$$


最终：
$$
Logits=HW_{vocab}
$$


得到：
$$
Logits\in\mathbb{R}^{B\times T\times30000}
$$


最后沿词表维度做 Softmax：
$$
P=Softmax(Logits)
$$


所以每个位置都会得到一个长度为 30000 的概率分布。

这就完成了从隐藏向量到下一个 Token 的预测。



## 维度变换

| 模块                    | 输入维度       | 输出维度        |
| ----------------------- | -------------- | --------------- |
| Token Embedding         | `[B,S]`        | `[B,S,512]`     |
| Positional Encoding     | `[B,S,512]`    | `[B,S,512]`     |
| Q/K/V Linear Projection | `[B,S,512]`    | 各 `[B,S,512]`  |
| Q/K/V Reshape           | 各 `[B,S,512]` | 各 `[B,S,8,64]` |
| Head Transpose          | `[B,S,8,64]`   | `[B,8,S,64]`    |
| QKᵀ                     | `[B,8,S,64]`   | `[B,8,S,S]`     |
| Softmax                 | `[B,8,S,S]`    | `[B,8,S,S]`     |
| Attention × V           | 两个注意力张量 | `[B,8,S,64]`    |
| Concat                  | `[B,8,S,64]`   | `[B,S,512]`     |
| Output Projection       | `[B,S,512]`    | `[B,S,512]`     |
| Residual + LN           | `[B,S,512]`    | `[B,S,512]`     |
| FFN Linear 1            | `[B,S,512]`    | `[B,S,2048]`    |
| ReLU                    | `[B,S,2048]`   | `[B,S,2048]`    |
| FFN Linear 2            | `[B,S,2048]`   | `[B,S,512]`     |
| Residual + LN           | `[B,S,512]`    | `[B,S,512]`     |
| Vocabulary Projection   | `[B,S,512]`    | `[B,S,30000]`   |

**1. Transformer 的主干隐藏维度基本不变。**

Transformer 的核心数据张量，通常一直保持 `[Batch, Sequence Length, Embedding Dimension]` 这三个维度。

这样设计是为了让多层网络可以直接堆叠，并且使用残差连接。

**2. Attention 负责改变 Token 之间的信息关系。**
$$
[B,h,S,d_k] \rightarrow[B,h,S,S] \rightarrow[B,h,S,d_v]
$$


这里最重要的是：
$$
QK^T:[S,d_k]\times[d_k,S]\rightarrow[S,S]
$$


它把特征向量之间的计算转换成 Token 之间的关联计算，再通过 V 把信息聚合回来。

**3. FFN 负责改变每个 Token 内部的特征表示。**
$$
512\rightarrow2048\rightarrow512
$$


它不改变 Token 数量，也不直接进行 Token 之间的信息交互。









## Attention



**我 爱 你**

每个 Token 经过 Embedding 之后变成一个 2 维向量(真实场景里通常是 512 或 1024 维,这里用 2 维方便手算):

| Token | 向量   |
| :---- | :----- |
| 我    | [1, 0] |
| 爱    | [0, 1] |
| 你    | [1, 1] |

把三行拼在一起,就得到输入矩阵 X,形状是 3×2(3 个 Token,每个 2 维)。

为了简化计算,我们假设 W_Q = W_K = W_V = 单位矩阵,所以 **Q = K = V = X**。真实训练中这三个矩阵是不同的,是学习得来的,这里先理解流程。

**第一步:计算 QK^T(谁和谁更相关?)**

有了 Q 和 K,我们要计算**每对 Token 之间的相关程度**。

直觉是这样的:两个向量越"相似",它们的**内积**(点积)就越大。比如两个向量 [1, 0] 和 [1, 0] 完全一样,内积是 1;两个向量 [1, 0] 和 [0, 1] 完全正交,内积是 0。

把所有 Token 两两都算一遍,就是矩阵乘法 **Q × K^T**。

**为什么 K 要转置?**

Q 和 K 都是 n × d 的矩阵(n 个 Token,每个 d 维),形状一样没法直接相乘。把 K 转置成 d × n,Q × K^T 的结果就是 **n × n 的分数矩阵**,每一格刚好对应一对 Token 的相似度。

<svg xmlns="http://www.w3.org/2000/svg" width="662" height="422" viewBox="0 0 662 422" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif">   <rect x="0" y="0" width="662" height="422" fill="#FFFFFF"/>   <text x="16" y="26" font-size="19" font-weight="bold" fill="#2B2B2B">Q × K<tspan baseline-shift="super" font-size="9">T</tspan>：K 转置后，每一格正好是一对 Token 的点积</text>   <text x="16" y="48" font-size="12.5" fill="#666666">例句｜我 爱 你 · 2 维向量，W_Q = W_K = 单位矩阵（示意）</text>   <g><rect x="628" y="8" width="26" height="26" rx="3" fill="#2E86C1"/><text x="641" y="27" font-size="12" font-weight="bold" fill="#fff" text-anchor="middle">R</text></g>    <!-- Q（3×2） -->   <text x="68" y="106" font-size="13" fill="#555" text-anchor="middle">d<tspan baseline-shift="sub" font-size="9">1</tspan></text>   <text x="110" y="106" font-size="13" fill="#555" text-anchor="middle">d<tspan baseline-shift="sub" font-size="9">2</tspan></text>   <text x="34" y="136" font-size="13" fill="#555" text-anchor="end">我</text>   <rect x="48" y="118" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="68" y="136" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="90" y="118" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="110" y="136" font-size="14" fill="#333" text-anchor="middle">0</text>   <text x="34" y="164" font-size="13" fill="#555" text-anchor="end">爱</text>   <rect x="48" y="146" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="68" y="164" font-size="14" fill="#333" text-anchor="middle">0</text>   <rect x="90" y="146" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="110" y="164" font-size="14" fill="#333" text-anchor="middle">1</text>   <text x="34" y="192" font-size="13" fill="#555" text-anchor="end">你</text>   <rect x="48" y="174" width="40" height="26" rx="5" fill="#D6E8D3" stroke="#8FC489" stroke-width="1.5"/><text x="68" y="192" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="90" y="174" width="40" height="26" rx="5" fill="#D6E8D3" stroke="#8FC489" stroke-width="1.5"/><text x="110" y="192" font-size="14" fill="#333" text-anchor="middle">1</text>    <!-- K^T（2×3） -->   <text x="270" y="106" font-size="13" fill="#555" text-anchor="middle">我</text>   <text x="312" y="106" font-size="13" fill="#555" text-anchor="middle">爱</text>   <text x="354" y="106" font-size="13" fill="#555" text-anchor="middle">你</text>   <text x="236" y="136" font-size="13" fill="#555" text-anchor="end">d<tspan baseline-shift="sub" font-size="9">1</tspan></text>   <rect x="250" y="118" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="270" y="136" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="292" y="118" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="312" y="136" font-size="14" fill="#333" text-anchor="middle">0</text>   <rect x="334" y="118" width="40" height="26" rx="5" fill="#D6E8D3" stroke="#8FC489" stroke-width="1.5"/><text x="354" y="136" font-size="14" fill="#333" text-anchor="middle">1</text>   <text x="236" y="164" font-size="13" fill="#555" text-anchor="end">d<tspan baseline-shift="sub" font-size="9">2</tspan></text>   <rect x="250" y="146" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="270" y="164" font-size="14" fill="#333" text-anchor="middle">0</text>   <rect x="292" y="146" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="312" y="164" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="334" y="146" width="40" height="26" rx="5" fill="#D6E8D3" stroke="#8FC489" stroke-width="1.5"/><text x="354" y="164" font-size="14" fill="#333" text-anchor="middle">1</text>    <!-- 分数矩阵 QK^T（3×3） -->   <text x="458" y="106" font-size="13" fill="#555" text-anchor="middle">我</text>   <text x="500" y="106" font-size="13" fill="#555" text-anchor="middle">爱</text>   <text x="542" y="106" font-size="13" fill="#555" text-anchor="middle">你</text>   <text x="424" y="136" font-size="13" fill="#555" text-anchor="end">我</text>   <rect x="438" y="118" width="40" height="26" rx="5" fill="#D9E6FB" stroke="#9DB8E0" stroke-width="1.5"/><text x="458" y="136" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="480" y="118" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="500" y="136" font-size="14" fill="#333" text-anchor="middle">0</text>   <rect x="522" y="118" width="40" height="26" rx="5" fill="#D9E6FB" stroke="#9DB8E0" stroke-width="1.5"/><text x="542" y="136" font-size="14" fill="#333" text-anchor="middle">1</text>   <text x="424" y="164" font-size="13" fill="#555" text-anchor="end">爱</text>   <rect x="438" y="146" width="40" height="26" rx="5" fill="#F4F4F4" stroke="#DDDDDD" stroke-width="1.5"/><text x="458" y="164" font-size="14" fill="#333" text-anchor="middle">0</text>   <rect x="480" y="146" width="40" height="26" rx="5" fill="#D9E6FB" stroke="#9DB8E0" stroke-width="1.5"/><text x="500" y="164" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="522" y="146" width="40" height="26" rx="5" fill="#D9E6FB" stroke="#9DB8E0" stroke-width="1.5"/><text x="542" y="164" font-size="14" fill="#333" text-anchor="middle">1</text>   <text x="424" y="192" font-size="13" fill="#555" text-anchor="end">你</text>   <rect x="438" y="174" width="40" height="26" rx="5" fill="#D9E6FB" stroke="#9DB8E0" stroke-width="1.5"/><text x="458" y="192" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="480" y="174" width="40" height="26" rx="5" fill="#D9E6FB" stroke="#9DB8E0" stroke-width="1.5"/><text x="500" y="192" font-size="14" fill="#333" text-anchor="middle">1</text>   <rect x="522" y="174" width="40" height="26" rx="5" fill="#D6E8D3" stroke="#8FC489" stroke-width="1.5"/><text x="542" y="192" font-size="14" fill="#333" text-anchor="middle">2</text>    <!-- 矩阵标题 -->   <text x="48" y="80" font-size="14" font-weight="bold" fill="#333">Q（3×2）</text>   <text x="250" y="80" font-size="14" font-weight="bold" fill="#333">K<tspan baseline-shift="super" font-size="9">T</tspan>（2×3）</text>   <text x="438" y="80" font-size="14" font-weight="bold" fill="#333">分数矩阵 QK<tspan baseline-shift="super" font-size="9">T</tspan>（3×3）</text>   <text x="196" y="152" font-size="26" font-weight="bold" fill="#333" text-anchor="middle">×</text>   <text x="392" y="152" font-size="24" font-weight="bold" fill="#333" text-anchor="middle">=</text>    <!-- 红框 -->   <rect x="40" y="231" width="200" height="40" rx="6" fill="#FBE4E2" stroke="#E8A9A4" stroke-width="1.5"/>   <text x="140" y="248" font-size="12.5" fill="#C05650" text-anchor="middle">不转置：Q(3×2) × K(3×2)</text>   <text x="140" y="264" font-size="12.5" fill="#C05650" text-anchor="middle">中间维度 2 ≠ 3，乘不了</text>    <!-- 箭头 + 绿框 -->   <line x1="532" y1="236" x2="542" y2="204" stroke="#8FC489" stroke-width="2"/>   <polygon points="542,198 536,209 548,209" fill="#8FC489"/>   <rect x="430" y="236" width="205" height="34" rx="6" fill="#E4F0E1" stroke="#8FC489" stroke-width="1.5"/>   <text x="532" y="258" font-size="12.5" fill="#4E8A4E" text-anchor="middle">「你」·「你」= 1×1 + 1×1 = 2</text>   <text x="438" y="292" font-size="11.5" fill="#888">行 = 谁在问（Query）  列 = 被看的词（Key）</text>    <text x="40" y="318" font-size="12.5" fill="#888">绿色：Q 的「你」行 × K<tspan baseline-shift="super" font-size="9">T</tspan> 的「你」列 → 分数矩阵右下角</text>   <text x="331" y="352" font-size="16" font-weight="bold" fill="#333" text-anchor="middle">转置让每个 Key 变成一列 → n×d 乘 d×n，得到 n×n 两两相似度</text>   <text x="646" y="388" font-size="11.5" fill="#999" text-anchor="end">卡码笔记：https://notes.kamacoder.com/</text>   <line x1="0" y1="398" x2="662" y2="398" stroke="#D6E4F0" stroke-width="1.5"/>   <text x="331" y="416" font-size="16" fill="#888" text-anchor="middle">Q×K转置矩阵乘法</text> </svg>

在我们的例子里,Q 是 3×2,K^T 是 2×3,结果是 **3×3 的分数矩阵**,每一格表示"**行 Token 对列 Token 的关注程度**"。

手算一下:

|        | 我   | 爱   | 你    |
| :----- | :--- | :--- | :---- |
| **我** | 1    | 0    | 1     |
| **爱** | 0    | 1    | 1     |
| **你** | 1    | 1    | **2** |

第一行第一列是 1,代表"我"对"我"的相似度是 1。第三行第三列是 **2**,代表"你"对自己的相似度最高——很合理,一个 Token 和自己当然最像。

**维度检查很重要**:Q(n × d_k) 乘以 K^T(d_k × n),结果是 (n × n)。





**第二步:缩放(为什么要除以√d_k?)**

上一步得到的分数,可能会非常大——尤其是当向量维度 d_k 很高的时候。

来看个例子,假设两个 64 维的向量,每个分量都是随机数,它们的内积期望值大概是 **64 倍**于 1 维的情况。分数越大,Softmax 之后的分布就越"尖锐":最大的那个接近 1,其他的接近 0。

这会导致什么?**Softmax 进入饱和区,梯度接近 0,模型根本学不动。**

解决方式很简单——除以 √d_k。

**为什么是除以√d_k,而不是 d_k?**

假设 Q 和 K 的每个分量都是均值为 0、方差为 1 的随机变量,那么它们的内积(d_k 个分量相乘再相加)的方差就是 d_k。除以 √d_k 之后,方差变回 1,分数的分布就稳定了。

我们的例子里 d_k = 2,√2 ≈ 1.41,缩放后:

|        | 我   | 爱   | 你       |
| :----- | :--- | :--- | :------- |
| **我** | 0.71 | 0    | 0.71     |
| **爱** | 0    | 0.71 | 0.71     |
| **你** | 0.71 | 0.71 | **1.41** |

分数被"压平"了一些,Softmax 就不会那么极端。





**第三步:Softmax(把分数变成权重)**

现在的分数还是普通数字,有正有负,我们需要把它们变成**概率**——非负,且每行加起来等于 1。

这正是 Softmax 做的事:



**对每一行单独做 Softmax**,以"我"这一行为例:

分数:[0.71, 0, 0.71]



总和 = 5.06,归一化后:



三行全部算完,得到**注意力权重矩阵 A**:

|        | 我   | 爱   | 你       |
| :----- | :--- | :--- | :------- |
| **我** | 0.40 | 0.20 | 0.40     |
| **爱** | 0.20 | 0.40 | 0.40     |
| **你** | 0.25 | 0.25 | **0.50** |

可以验证,每行加起来都等于 1 ✅

"你"关注自己的权重是 0.50,是关注另外两个词(各 0.25)的 2 倍。这说明 Attention 自动判断出:在当前这句话里,"你"最应该关注自己携带的信息。





Self-Attention 就是让每个词去看它和其他所有词的关系，然后根据关系远近决定关注多少。

相比word2vec：根据上下文里其他词的信息，动态调整这个词的表示。

Self-Attention 用三个矩阵把每个 Token 映射成三个向量： 

Q（Query）：我在找什么？——当前词想知道自己和谁有关系 

K（Key）：我有什么？——每个词能提供什么信息 

V（Value）：我的内容是什么？——每个词的实际信息





第四步:加权求和(用权重"取"出信息)

最后一步,用注意力权重矩阵 A 对 V 做加权求和:



A 是 3×3,V 是 3×2,输出是 **3×2**,和输入 X 同形。

以"你"为例,它的权重行是 [0.25, 0.25, 0.50],V 矩阵的三行分别是:

- v₁(我)= [1, 0]
- v₂(爱)= [0, 1]
- v₃(你)= [1, 1]

你

"你"的输出向量 [0.75, 0.75] 是三个 Token 信息的**加权混合**,但对自身的权重更大。

这就是 Attention 的本质:**每个 Token 的输出,都是全局信息的一次加权聚合,权重由相似度决定。**



**串起整个流程**



| 步骤 | 操作          | 输入                  | 输出              | 目的                          |
| :--- | :------------ | :-------------------- | :---------------- | :---------------------------- |
| ①    | Q × K^T       | Q(n×d), K(n×d)        | 分数矩阵(n×n)     | 计算每对 Token 的相似度       |
| ②    | ÷ √d_k        | 分数矩阵(n×n)         | 缩放后的分数(n×n) | 防止分数过大导致梯度消失      |
| ③    | Softmax(按行) | 缩放后的分数(n×n)     | 权重矩阵(n×n)     | 把分数变成概率权重,行和为 1   |
| ④    | × V           | 权重矩阵(n×n), V(n×d) | 输出(n×d)         | 按权重加权求和,聚合上下文信息 |

**输入是 n×d,输出还是 n×d,维度不变,但每个 Token 的向量里已经融合了全局的上下文信息。**









拿"我去银行存钱"举例： 

"银行"的 Q 去问：谁和我有关系？ 

"存钱"的 K 回答：和我有关系！ 

"河边"的 K 回答：和我没关系 

然后根据关系远近加权，把"存钱"的 V 拿过来，更新"银行"的表示

Q 找对象，K 判断匹不匹配，V 提供实际内容。 这就是 Self-Attention 的核心逻辑。



```mermaid
flowchart TD
    subgraph 输入词
        A["我"]
        B["去"]
        C["银行"]
        D["存钱"]
    end
    C --> CQ["银行的Q<br/>谁和我有关系?"]
    %% Key
    A --> AK["我的K<br/>0.1"]
    B --> BK["去的K<br/>0.15"]
    D --> DK["存钱的K<br/>0.75"]
    %% Value
    AK --> AV["我的V"]
    BK --> BV["去的V"]
    DK --> DV["存钱的V"]
    %% 连线
    CQ -.-> AK
    CQ -.-> BK
    CQ --> DK
    AV --> RES["银行新表示 ≈ 金融语义<br/>=0.75×存钱V + 0.15×去V + 0.1×我V"]
    BV --> RES
    DV --> RES
    %% 标注
    classDef q fill:#e6f0ff,stroke:#333
    classDef k fill:#f8cccc,stroke:#333
    classDef v fill:#fff2b3,stroke:#333
    classDef dk fill:#c9e8cb,stroke:#333
    classDef dv fill:#c9e8cb,stroke:#333
    classDef res fill:#e9dff2,stroke:#333
    class CQ q
    class AK,BK k
    class AV,BV v
    class DK dk
    class DV dv
    class RES res
```

为什么上下文质量决定了输出质量？ 

因为 Self-Attention 的本质就是"根据上下文决定关注什么"。你给模型的上下文里全是噪音，注意力 就会分配给不该关注的地方；你给的上下文全是相关信息，注意力就能聚焦到正确的内容上。 

这就解释了为什么： 

模糊的 Prompt 效果差：上下文里没有明确的关键信息，注意力被分散到无关内容上 

结构化的 Prompt 效果好：清晰的结构让注意力更容易找到关键信息 

上下文里塞太多无关代码质量下降：无关信息抢占了注意力，关键信息被稀释



Softmax 注意力权重确实会受到其他 Token 的 Key 影响，但不能简单地理解成噪音越多，关键 Token 获得的注意力就必然越少。

尤其是在 Decoder-Only 模型中，注意力分配还受到因果 Mask 的限制。

更准确的说法是：无关上下文可能引入干扰、增加信息检索难度，并影响模型对关键内容的利用效率。



**Q1：为什么不直接用 X 去算 Attention，非要搞三个矩阵？**

因为查询、匹配、传递是三种不同的语义角色。W_Q、W_K、W_V 是可学习的，训练过程中模型会学到：Q 关注"我需要什么特征"，K 关注"我有什么特征"，V 关注"我要传递什么内容"。如果不分三个矩阵，模型没法区分这三种角色。

**Q2：为什么是 Q @ K^T，不是 K @ Q^T？**

**Q @ K^T 的第 i 行是第 i 个 Query 对所有 Key 的打分**，softmax 按行归一化，正好得到"第 i 个词把注意力怎么分给所有词"。K @ Q^T 是它的转置，如果照样按行做 softmax，归一化的对象就变成"一个 Key 被所有 Query 打的分"，含义错了。

**Q3：d_k、d_v、d_model 的关系是什么？**

- d_model 是输入输出的维度，通常是 512 或 1024
- d_k = d_v = d_model / num_heads（Multi-Head 会讲）
- 单头 Attention 里通常 d_k = d_v = d_model，为了简化

**Q4：Attention 的时间复杂度是多少？**

O(L² · d_model)。瓶颈在 Q @ K^T 得到 (L, L)，然后再乘 V。序列长度翻倍，这部分计算量翻 4 倍，这也是长上下文推理贵的根源之一。

















1. 为什么用三角函数?

位置编码需要满足几个条件:

1. 每个位置的编码唯一,不能有两个位置一模一样
2. 位置之间的"距离"有规律,相邻位置的编码应该相似,距离越远越不同
3. 可以泛化到更长的序列,训练时没见过的位置也能用



2. 为什么不同维度用不同频率?

位置编码是一个和 Token Embedding 等长的向量,比如 512 维。

正弦编码的聪明之处在于:不同维度使用不同频率的波。

- 低维度:频率高,变化快 → 区分近距离的位置(第1个词 vs 第2个词)
- 高维度:频率低,变化慢 → 区分远距离的位置(第1个词 vs 第100个词)



3. 为什么分数是 2i/d?

分母 10000^(2i/d) 控制频率。i 从 0 到 d/2,分母从 1 逐渐增大到 10000,频率从高到低。

这样设计的好处是:低维度(i 小)频率高,能区分相邻位置;高维度(i 大)频率低,能区分远距离位置。一个位置编码向量的 512 维,就像 256 把不同精度的尺子,共同唯一标识这个位置。



4. 为什么偶数维用 sin,奇数维用 cos?

sin 和 cos 是正交的,这样可以保证位置编码的不同维度之间尽可能独立,不会互相干扰。同时,sin 和 cos 的组合可以用三角恒等式表示位置之间的相对关系，这对模型学习相对位置很有帮助。



位置编码是固定的,还是学出来的?

原始 Transformer 论文用的是**固定的正弦编码**,不参与训练,直接按公式算好。

但后来很多模型(比如 BERT)用的是**可学习的位置编码**——位置编码也是一组参数,和词向量一起随训练更新。

两种方式在实践中效果相差不大,但各有侧重:

|                | 正弦编码(固定)           | 可学习编码                                 |
| :------------- | :----------------------- | :----------------------------------------- |
| **参数量**     | 无额外参数               | 多一组位置参数(max_len × d_model)          |
| **长序列泛化** | 理论上可以外推到更长序列 | 受训练长度限制,超过 max_len 需要插值或截断 |
| **训练成本**   | 无需学习,直接用          | 需要学习,但通常收敛很快                    |
| **代表模型**   | 原始 Transformer         | BERT、GPT-2                                |
| **适用场景**   | 序列长度不固定、需要外推 | 序列长度固定、训练数据充足                 |

工程权衡:固定编码省参数、能外推,但不一定最适合当前任务;可学习编码能针对任务优化,但不能外推到训练时没见过的长度。



但现代大模型(比如 Llama、Qwen)基本都改用了 RoPE(Rotary Position Embedding,旋转位置编码),这是一种相对位置编码:

- 不是给每个位置一个固定的向量,而是在计算 Attention 时,根据两个 Token 之间的**相对距离**来调整它们的相似度
- 用旋转矩阵编码位置,天然支持长序列外推
- 不增加额外参数,计算效率高

RoPE 通过旋转 Q、K 向量，使注意力计算能够体现相对位置信息。

位置编码就是给每个 Token 打上一个"位置标签"，让模型知 道这个词在句子的哪个位置。



1. 位置编码为什么是"加"到 Token Embedding 上,而不是"拼接"?

拼接会增加维度,比如 Token Embedding 是 512 维,位置编码也是 512 维,拼接之后就是 1024 维,参数量和计算量都会翻倍。加法不改变维度,更高效。

而且,加法隐含了一个假设:语义信息和位置信息是独立的、可以线性叠加的。实践中这个假设基本成立。

2. 位置编码会不会"覆盖"Token Embedding 的语义信息?

不会。位置编码的数值范围在 [-1, 1] 之间,Token Embedding 的数值范围通常也在这个量级。两者相加之后,语义信息和位置信息都保留了下来,只是混合在同一个向量里。

Attention 机制会自动学习如何从这个混合向量里提取有用的信息。

3. 正弦位置编码能外推到无限长的序列吗?

理论上可以,因为正弦函数是连续的,任何位置都能算出一个编码。但实际上,模型在训练时只见过有限长度的序列(比如 512),外推到更长序列时效果会下降,因为模型没学过怎么处理那些位置。

RoPE 的设计天然支持长序列外推,效果比正弦编码好。

4. 为什么 BERT 用可学习位置编码,GPT 用正弦编码?

这主要是历史选择。BERT 的序列长度是固定的(max_len = 512),训练数据充足,用可学习编码能针对任务优化。GPT 的序列长度不固定,用正弦编码能外推到更长序列。

但后来发现,可学习编码和正弦编码效果差不多,现在大部分模型都改用 RoPE 了。

5. 位置编码只在输入层加一次,后面的层怎么知道位置?

位置信息加到 Token Embedding 之后,会通过 Attention 和 FFN 传递到后续的层。每一层的 Attention 计算都会用到前一层的输出,位置信息就隐式地保留在了每一层的表示里。

不需要每一层都加一次位置编码,只在输入层加一次就够了。



为什么长上下文后面模型会"忘记"前面的内容？ 

位置编码有一个隐含的问题：模型在训练时见过的位置范围是有限的。 如果一个模型训练时最长只见过 4096 个 Token 的文本，那它对第 5000 个位置的位置编码就没有学 过。虽然可以通过外推（extrapolation）来处理更长的位置，但效果会下降。 

这就解释了： 

为什么上下文窗口有硬上限：超出训练时见过的位置范围，位置编码就不可靠了 

为什么超长上下文质量会下降：即使模型声称支持 200K 上下文，后半部分的注意力质量也不如 前半部分 

为什么重要信息要放在 Prompt 开头或结尾：模型对中间位置的信息关注度天然较低，这是所谓 的"中间迷失"（Lost in the Middle）问题

**文章把长上下文质量下降主要归因于位置编码，这是错误的。**

长上下文质量下降涉及多个因素：

1. 位置编码的长度泛化能力。
2. 注意力机制对长距离信息的利用能力。
3. 训练数据中长上下文样本的数量和质量。
4. 上下文中的干扰信息。
5. 模型对不同位置的信息检索能力。

不能把它们全部归结为位置编码。

尤其是 Lost in the Middle。

这是一种通过实验观察到的现象：模型在某些长上下文检索任务中，对开头和结尾的信息利用效果较好，对中间的信息利用效果较差。

它并不意味着 Transformer 的注意力机制天生不关注中间位置。





这些设计是为了**加速、稳定或优化表现**，但理论上可以简化。

| 模块                              | 功能             | 是否可简化                                  |
| --------------------------------- | ---------------- | ------------------------------------------- |
| **多层堆叠 (12/24/48 层)**        | 深度带来表达能力 | ✅ 可用轻量结构（Performer, Longformer）简化 |
| **复杂的前馈比例（比如4倍扩张）** | 增强非线性       | ✅ 可调小，损失不大                          |
| **Dropout / Mask / Bias 细节**    | 稳定训练         | ✅ 依情况可省略或合并                        |









## Transformer 的局限性

### O(n²) 计算复杂度

标准 Attention 的复杂度是 \(O(n^2d)\)，不是单纯只有 \(O(n^2)\)，这里通常把隐藏维度 \(d\) 视为固定常数

Self-Attention 的计算量和序列长度的平方成正比。序列长度翻一倍，计算量翻四倍。

这就是为什么： 

Token 计费：序列越长成本越高，不只是线性增长，是平方级增长 

**这是错误的。**

需要严格区分三个概念：

| 指标                          | 与序列长度的关系                                  |
| ----------------------------- | ------------------------------------------------- |
| Token 数量                    | 线性增长                                          |
| 常见 API Token 计费           | 通常按输入、输出 Token 数线性计费，具体看价格规则 |
| 标准全注意力的 Prefill 计算量 | 近似平方级增长                                    |

上下文窗口不能无限大：200K 上下文的注意力计算量已经是 40 亿级别，硬件扛不住更大了 

长对话越来越慢：对话越长，每次新生成都要对全部历史做注意力计算

控制上下文

**上下文窗口为什么有上限？**

也不能简单说是 O(n²) 导致的。

实际上还涉及：

- 模型训练和位置编码支持的长度。
- Prefill 的计算量和显存占用。
- KV Cache 的显存占用。
- 推理服务的吞吐量和并发管理。
- 产品设计、成本和服务限制。

这些共同决定了模型最终能支持多大的 Context Window。



### 位置编码的外推问题

前面讲过，模型对训练时没见过的位置编码不可靠。即使做了长度外推优化，超长上下文的质量也 会打折扣。 目前的缓解方案： 

RoPE（旋转位置编码）：目前主流方案，GPT-4、LLaMA 都在用，外推能力比正弦编码好 

YaRN / NTK-Aware：通过调整频率来扩展位置编码的有效范围 

滑动窗口注意力：不做全局注意力，只在局部窗口内算，牺牲一些全局信息换取更长的有效长度 



### 中间迷失（Lost in the Middle）

Transformer 对输入中间部分的信息关注度明显低于开头和结尾。 无论模型多大、上下文多长，这个现象都存在。

原因复杂，但和注意力分配机制有关——开头信息 因为位置靠前，对所有后续 Token 都有影响；结尾信息因为距离生成位置最近，也天然获得更多关 注。中间的信息两边都不靠，容易被忽略。





### 生成是串行的

Decoder-Only 模型生成 Token 是一个一个来的，第 N 个 Token 必须等前 N-1 个 Token 生成完。这 种自回归特性决定了生成速度有上限。 

Speculative Decoding（投机解码）是一种加速方案：先用小模型快速生成几个候选 Token，再用大 模型并行验证，对的留下、错的重新生成。但本质还是没改变串行生成的事实。 

生成比理解慢得多，需要大量输出的场景要考虑流式返回。 

















