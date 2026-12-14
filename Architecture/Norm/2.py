import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

# ===================== 手写 BatchNorm2d =====================
class MyBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        self.eps = eps

    def forward(self, x):
        # 对每个通道计算均值与方差（跨 batch、height、width）
        mean = x.mean(dim=[0, 2, 3], keepdim=True)
        var = x.var(dim=[0, 2, 3], keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


# ===================== CNN 网络 =====================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = MyBatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = MyBatchNorm2d(32)
        self.fc = nn.Linear(32 * 8 * 8, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.max_pool2d(x, 2)
        x = x.flatten(1)
        return self.fc(x)


# ===================== 示例输入 =====================
transform = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor()
])
dataset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
img, label = dataset[0]
x = img.unsqueeze(0)  # (1,3,32,32)

# ===================== 前向传播 =====================
model = SimpleCNN()
with torch.no_grad():
    y = model(x)

print("输出 logits:", y)
