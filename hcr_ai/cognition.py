from torch import nn

class LatentReasoner(nn.Module):
    def __init__(self, dim=256, steps=2):
        super().__init__()
        self.steps = steps
        self.update = nn.GRUCell(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, state):
        latent = state
        for _ in range(self.steps):
            latent = self.norm(self.update(state, latent))
        return latent

class WorldModelHead(nn.Module):
    def __init__(self, dim=256, state_dim=6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(),
                                 nn.Linear(128, state_dim))

    def forward(self, latent):
        return self.net(latent)
