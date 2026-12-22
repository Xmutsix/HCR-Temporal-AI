import torch
from torch import nn

class TemporalTransformer(nn.Module):
    def __init__(self, dim=256, layers=4, heads=8, dropout=0.1, max_len=16):
        super().__init__()
        self.max_len = max_len
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers,
                                             norm=nn.LayerNorm(dim),
                                             enable_nested_tensor=False)
        self.time_embed = nn.Parameter(torch.randn(1, max_len, dim) * 0.01)

    def forward(self, sequence):
        sequence = sequence[:, -self.max_len:]
        t = sequence.shape[1]
        return self.encoder(sequence + self.time_embed[:, -t:])[:, -1]
