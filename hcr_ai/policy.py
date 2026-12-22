import torch
from torch import nn

class DenoiseMLP(nn.Module):
    def __init__(self, dim=256, action_dim=2, horizon=12):
        super().__init__()
        self.horizon, self.action_dim = horizon, action_dim
        self.time_embed = nn.Embedding(32, 32)
        self.net = nn.Sequential(
            nn.Linear(horizon * action_dim + dim + 32, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, horizon * action_dim))

    def forward(self, noisy_actions, condition, step):
        t = torch.full((condition.shape[0],), int(step), device=condition.device,
                       dtype=torch.long).clamp(0, 31)
        x = torch.cat([noisy_actions.flatten(1), condition, self.time_embed(t)], dim=-1)
        return self.net(x).view(-1, self.horizon, self.action_dim)

class DiffusionActionPolicy(nn.Module):
    def __init__(self, dim=256, action_dim=2, horizon=12, steps=4):
        super().__init__()
        self.horizon, self.action_dim, self.steps = horizon, action_dim, steps
        self.denoiser = DenoiseMLP(dim, action_dim, horizon)

    @torch.no_grad()
    def sample(self, condition):
        x = torch.randn(condition.shape[0], self.horizon, self.action_dim,
                        device=condition.device)
        for i in reversed(range(self.steps)):
            eps = self.denoiser(x, condition, i)
            x = x - eps / float(i + 1)
        return torch.sigmoid(x)
