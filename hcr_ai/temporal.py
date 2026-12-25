"""Temporal memory for HCR-Temporal AI v2."""
import torch
from torch import nn


class TemporalTransformer(nn.Module):
    """Encode an ordered window of visual observations into its latest state.

    The model only receives past observations at runtime. The last token is the
    decision point, so bidirectional attention inside the supplied history does
    not expose future game frames. A triangular causal mask is intentionally not
    used: every token in this input window is already in the past relative to the
    final decision point, and only the final token is returned for prediction.
    A causal mask would be required if the model emitted predictions at every
    position of the window, or if future frames were included in the input.
    """
    def __init__(self, dim=512, layers=6, heads=8, dropout=0.1, max_len=32):
        super().__init__()
        if dim % heads:
            raise ValueError(f"hidden dimension {dim} must be divisible by {heads}")
        self.max_len = int(max_len)
        self.time_embed = nn.Parameter(torch.zeros(1, self.max_len, dim))
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, norm=nn.LayerNorm(dim),
            enable_nested_tensor=False)

    def forward(self, sequence):
        if sequence.ndim != 3:
            raise ValueError("sequence must have shape (batch, time, features)")
        if sequence.shape[1] == 0:
            raise ValueError("temporal sequence cannot be empty")
        sequence = sequence[:, -self.max_len:]
        t = sequence.shape[1]
        return self.encoder(sequence + self.time_embed[:, -t:])[:, -1]
