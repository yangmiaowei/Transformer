# BatchNorm vs LayerNorm

[TOC]





视觉模型用batchnorm，语言模型用layernorm？原因？公式？



为什么语言模型（如 Transformer）不用 BatchNorm？

序列长度不固定、Batch 不可对齐

语言模型的输入是 句子序列，长度差异大，填充 (padding) 导致 batch 统计不准确。而 BatchNorm 强依赖跨样本统计。

自回归生成模式下 batch 不稳定

在推理（生成）阶段，语言模型往往一次生成一个 token，batch 大小为 1，这时 BN 完全失效（统计量没意义）。

Transformer 的特征是“每个 token 的上下文依赖”

语言模型更关注 token 之间的相对关系，而不是“通道间全局统计”，因此 LayerNorm 在特征维度归一化更合理。

BatchNorm 适合并行、空间一致的图像；LayerNorm 适合序列化、依赖上下文的语言。
$$
\hat{x}_i = \frac{x_i - \mu_{\text{batch}}}{\sigma_{\text{batch}} + \epsilon}
$$

$$
\hat{x}_i = \frac{x_i - \mu_{\text{layer}}}{\sigma_{\text{layer}} + \epsilon}
$$

$$
\text{BN: } y_i = \gamma \cdot \frac{x_i - \mu_{\text{batch}}}{\sigma_{\text{batch}} + \epsilon} + \beta
$$

$$
\text{LN: } y_i = \gamma \cdot \frac{x_i - \mu_{\text{layer}}}{\sigma_{\text{layer}} + \epsilon} + \beta
$$





## BatchNorm

BatchNorm 通常用于 **卷积层或全连接层**，它是对 **批次维度（batch）** 做归一化，也就是说不同样本会互相影响。

思路：对 mini-batch 内同一特征维度上的激活值进行归一化

计算：对每一层的某个特征维度，计算 batch 内的均值和方差：
$$
\hat{x} = \frac{x - \mu_{\text{batch}}}{\sigma_{\text{batch}}}
$$

$$
\hat{x}_i = \frac{x_i - \mu_\text{batch}}{\sqrt{\sigma_\text{batch}^2 + \epsilon}}
$$



特点：

- 依赖于 batch size。
- 在 CNN 中非常有效，因为图像任务通常 batch size 较大，且不同样本之间的分布差异不大。



## LayerNorm

LayerNorm 通常用于 **Transformer、RNN 等序列模型**，它是对 **特征维度（最后一维）** 做归一化，每个样本独立。

思想：对同一样本内的所有特征维度进行归一化。

计算：在每个 token 的隐藏向量上计算均值和方差：
$$
\hat{x} = \frac{x - \mu_{\text{layer}}}{\sigma_{\text{layer}}}
$$

$$
\hat{x}_i = \frac{x_i - \mu_\text{layer}}{\sqrt{\sigma_\text{layer}^2 + \epsilon}}
$$



特点：

- 不依赖 batch size。
- 每个 token 独立归一化，适合序列建模。



## 区别

由此可知，批归一化需要先计算一个小批量数据中每个通道上所有样本特征图的均值和方差，然后再根据对应的公式进行标准化。可见，此时小批量样本的数量便会影响均值和方差的估计结果。同时，在循环神经网络中由于每个样本的序列长度并不相同，如果使用批归一化进行标准化，那么当模型推理时只要出现样本序列长度大于训练时最长的样本序列长度时，那么归一化过程将无法进行，因为此时需要对每个时间片的输出结果进行标准化并输入到下一个时刻中。除此之外，对于训练数据来说其长度越长则对应的样本数量将会越少，如果仍旧使用批归一化这类跨样本的归一化方法，那么极端情况下将会出现归一化失真的情况。

<img src="images/image-20261205043832666.png" alt="image-20261205043832666" style="zoom: 33%;" />

x 轴（N）：小批量样本数量

y 轴（D）：词向量维度

z 轴（L）：样本序列长度

即图中有 5 个样本，从左到右其长度分别为 5、2、4、3 和 6，且每个词的维度为 4 维。

如果此时对于整个小批量样本同时在 z 轴这个维度上采用批归一化进行标准化，那么在对进行第 3 个词的位置进行标准化时第 2 个样本便不会参与，进一步在对第 6 个词的位置进行标准化时便只有第 5 个词参与，而这便会影响整个归一化结果。退一步来说，即便通过这样的方式进行标准化，那么当测试样本的长度大于 6 时，该位置便没有对应的批归一化模型参数。

由于跨样本间进行标准化会受到上述因素的影响，因此层归一化提出了以每个样本为独立单位进行标准化的思想。具体地，对于普通的前馈神经网络来说，以每个样本当前层的所有神经元为整体进行标准化；对于卷积神经网络来说，以每个样本在当前层的所有特征通道为整体进行标准化；对于循环神经网络来说，则是以每个样本在当前时刻的输出向量为整体进行标准化，即图中 y 轴所在的维度。

从归一化的计算过程来看，层归一化同批归一化的计算公式类似，即先计算均值和方差，然后进行标准化，最后再进行缩放和平移，唯一的差别在于两者选择归一化的维度不同，但也有研究表明缩放和平移操作反而会对于层归一化有害。

![image-20261205044423977](images/image-20261205044423977.png)

如图 2 所示，左右两边分别是批归一化和层归一化的归一化维度示意图，其一共包含有 2 个样本和 3 个特征通道。从图 2 (a) 可以看出，批归一化在进行标准化时是将所有小批量样本看成一个整体，并逐一对每个通道进行标准化，且每个通道有各自独立的均值 $\mu_i$、方差 $\sigma_i^2$ 和权重参数 $\gamma_i$, $\beta_i$（4 个值均为标量）；对于图 2 (b) 中的层归一化来说，它在进行标准化时是将每个样本看做一个整体，并同时对所有通道进行标准化，且每个样本均有各自独立的均值 $\mu_i$ 和方差 $\sigma_i^2$（2 个值均为标量），但共享权重参数 $\gamma$, $\beta$（2 个值均为向量，维度为 $p \times q \times c$，分别表示特征图的长、宽和通道数）。





https://chatgpt.com/c/68f5adf6-ed48-832c-a97b-695497007bda

------

## 🖼️ 一、BatchNorm 手写实现（图片示例）

我们拿一张真实图片（灰度或RGB都行）当输入，模拟 CNN 卷积后的一层输出。
公式如下：

\[ \hat{x}_{n,c,h,w} = \frac{x_{n,c,h,w} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}} \]

- \(\mu_c\)：该通道在整个 batch + 空间范围上的均值  
- \(\sigma_c^2\)：方差  
- 对每个通道 c 独立归一化

------

### 🧩 代码示例

```
import torch
import torchvision.transforms as T
from PIL import Image

# 1. 读取真实图片
img = Image.open("example.jpg").convert("RGB")

# 转为Tensor，范围[0,1]
transform = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor()
])
x = transform(img).unsqueeze(0)  # (1, 3, 32, 32)

# 模拟 batch 有2张图
x = torch.cat([x, x], dim=0)  # (2, 3, 32, 32)

# 2. 手写 BatchNorm
epsilon = 1e-5

# 按通道计算均值和方差
mean = x.mean(dim=[0, 2, 3], keepdim=True)  # (1, 3, 1, 1)
var = x.var(dim=[0, 2, 3], keepdim=True, unbiased=False)

# 归一化
x_hat = (x - mean) / torch.sqrt(var + epsilon)

# 加上可学习参数 gamma, beta
gamma = torch.ones_like(mean)
beta = torch.zeros_like(mean)
y = gamma * x_hat + beta

print("输入形状:", x.shape)
print("输出形状:", y.shape)
print("每个通道的均值:", y.mean(dim=[0,2,3]))
print("每个通道的方差:", y.var(dim=[0,2,3]))
```

✅ 输出结果应该显示：

- 均值接近 0
- 方差接近 1
  说明 BatchNorm 手写成功。

------

## 🗣️ 二、LayerNorm 手写实现（文本示例）

我们用一句真实的英文句子，手写计算 LayerNorm。
LayerNorm 公式：

\[ \hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} \]

- 这里的均值和方差是在**特征维度上**计算的（即对每个 token 的 embedding 独立处理）。

------

### 🧩 代码示例

```
import torch
from transformers import AutoTokenizer, AutoModel

# 用一个小模型生成文本向量
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")

sentence = "I love studying deep learning."
inputs = tokenizer(sentence, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    x = outputs.last_hidden_state  # (batch=1, seq_len, hidden=768)

# 手写 LayerNorm
epsilon = 1e-5
mean = x.mean(dim=-1, keepdim=True)  # 每个token的均值
var = x.var(dim=-1, keepdim=True, unbiased=False)
x_hat = (x - mean) / torch.sqrt(var + epsilon)

# gamma, beta 可学习参数
gamma = torch.ones_like(x_hat)
beta = torch.zeros_like(x_hat)
y = gamma * x_hat + beta

print("输入形状:", x.shape)
print("输出形状:", y.shape)
print("第一个token的均值:", y[0,0].mean().item())
print("第一个token的方差:", y[0,0].var().item())
```

✅ 输出结果：

- 每个 token（比如 “I”, “love”, …）归一化后均值≈0，方差≈1  
- 每个样本（句子）**独立计算**，不会受 batch 其他句子影响。

------

## 🔍 总结对比

| 项目           | BatchNorm（图像）  | LayerNorm（文本）       |
| -------------- | ------------------ | ----------------------- |
| 归一化维度     | batch + H + W      | 每个 token 的 hidden 维 |
| 是否跨样本统计 | ✅ 是               | ❌ 否                    |
| 典型输入       | 图片张量 (N,C,H,W) | 句子向量 (N,L,H)        |
| 核心作用       | 稳定卷积特征分布   | 稳定序列特征分布        |

------

是否希望我帮你画一个图示，对比这两个归一化的“统计方向”（BatchNorm 跨样本，LayerNorm 跨特征）？
能让你在复现论文时一眼看懂区别。
