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
