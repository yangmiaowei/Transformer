import torch
from torch import nn

class LabelSmoothing(nn.Module):
    "Implement label smoothing."

    def __init__(self, size, padding_idx, smoothing=0.0):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None

    def forward(self, x, target):
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        # as_tuple keeps a 1-d index for zero, one, or many pad rows.
        # squeeze() on a single match collapses to a scalar, which index_fill_ rejects.
        mask = torch.nonzero(target == self.padding_idx, as_tuple=True)[0]
        true_dist.index_fill_(0, mask, 0.0)
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach())
