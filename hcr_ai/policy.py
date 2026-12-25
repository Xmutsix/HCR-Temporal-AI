"""Deterministic multi-step pedal policy for HCR-Temporal AI v2."""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalActionPolicy(nn.Module):
    """Predict independent gas/brake probabilities for the next action horizon.

    A deterministic supervised head is intentionally used before introducing
    reinforcement learning. It is easier to diagnose and does not inject random
    diffusion noise into a latency-sensitive game controller.
    """
    def __init__(self, dim=512, action_dim=2, horizon=12, dropout=0.1):
        super().__init__()
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, self.horizon * self.action_dim),
        )

    def forward(self, condition):
        return self.net(condition).view(
            condition.shape[0], self.horizon, self.action_dim)

    def loss(self, condition, actions, pos_weight=None):
        """Binary cross entropy over genuinely future, time-aligned pedal labels."""
        logits = self(condition)
        if logits.shape != actions.shape:
            raise ValueError(
                f"action target shape {tuple(actions.shape)} does not match "
                f"policy output {tuple(logits.shape)}")
        weight = None
        if pos_weight is not None:
            weight = torch.as_tensor(
                pos_weight, device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(
            logits, actions.to(dtype=logits.dtype), pos_weight=weight)

    @torch.no_grad()
    def sample(self, condition):
        """Return deterministic probabilities with shape (B, horizon, 2)."""
        return torch.sigmoid(self(condition))


# Compatibility name for external scripts that imported the old policy class.
# Its implementation is now deterministic; no diffusion sampling is performed.
DiffusionActionPolicy = TemporalActionPolicy
