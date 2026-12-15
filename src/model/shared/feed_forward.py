from torch import nn


class PositionwiseFeedForward(nn.Module):
    """Position-wise FFN: Linear → activation → Dropout → Linear.

    Encoder–Decoder defaults to ReLU; GPT defaults to GELU.
    Dropout sits between activation and the second linear (Annotated style).
    """

    def __init__(self, d_model, d_ff, dropout=0.1, activation="relu"):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation!r}")

    def forward(self, x):
        return self.w_2(self.dropout(self.activation(self.w_1(x))))
