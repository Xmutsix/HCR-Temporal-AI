import torch
from torch import nn
import torch.nn.functional as F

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
        """step: one int for the whole batch, or a tensor with a step per sample."""
        t = torch.as_tensor(step, device=condition.device, dtype=torch.long)
        t = t.expand(condition.shape[0]).clamp(0, 31)
        x = torch.cat([noisy_actions.flatten(1), condition, self.time_embed(t)], dim=-1)
        return self.net(x).view(-1, self.horizon, self.action_dim)

class DiffusionActionPolicy(nn.Module):
    def __init__(self, dim=256, action_dim=2, horizon=12, steps=4):
        super().__init__()
        self.horizon, self.action_dim, self.steps = horizon, action_dim, steps
        self.denoiser = DenoiseMLP(dim, action_dim, horizon)

    def loss(self, condition, actions):
        """Training objective that matches `sample`.

        `sample` walks a straight line from noise to the plan, so the denoiser must
        predict x_t - x_0, the offset still left to remove. Training it to predict
        the noise instead (textbook DDPM) makes `sample` return garbage.

        actions: (batch, horizon, action_dim) in [0, 1].
        """
        plan = torch.logit(actions.clamp(0.02, 0.98))  # inverse of sigmoid in sample
        noise = torch.randn_like(plan)
        step = torch.randint(self.steps, (plan.shape[0],), device=plan.device)
        t = ((step + 1) / self.steps).view(-1, 1, 1)
        noisy = (1 - t) * plan + t * noise
        return F.mse_loss(self.denoiser(noisy, condition, step), noisy - plan)

    @torch.no_grad()
    def sample(self, condition):
        x = torch.randn(condition.shape[0], self.horizon, self.action_dim,
                        device=condition.device)
        for i in reversed(range(self.steps)):
            offset = self.denoiser(x, condition, i)
            x = x - offset / float(i + 1)
        return torch.sigmoid(x)
