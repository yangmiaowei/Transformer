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