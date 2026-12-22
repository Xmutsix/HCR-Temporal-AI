import torch
from torch import nn
import torch.nn.functional as F

def conv_block(cin, cout, stride=2):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.SiLU(inplace=True)
    )

class GazeController(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim, 128), nn.SiLU(),
                                 nn.Linear(128, 3))

    def forward(self, context):
        raw = self.net(context)
        center = torch.sigmoid(raw[:, :2])
        scale = 1.0 + torch.sigmoid(raw[:, 2:3])
        return center, scale

class FoveatedEncoder(nn.Module):
    def __init__(self, feature_dim=256, peripheral=(160, 90),
                 medium=(320, 180), foveal=(192, 192)):
        super().__init__()
        self.peripheral, self.medium, self.foveal = peripheral, medium, foveal
        self.peripheral_net = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(64, feature_dim), nn.LayerNorm(feature_dim))
        self.medium_net = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(64, feature_dim), nn.LayerNorm(feature_dim))
        self.foveal_net = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 96),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(96, feature_dim), nn.LayerNorm(feature_dim))
        self.gaze = GazeController(feature_dim)
        self.fuse = nn.Sequential(nn.Linear(feature_dim * 3 + 3, feature_dim),
                                  nn.LayerNorm(feature_dim), nn.SiLU())

    def crop(self, image, center, scale):
        b = image.shape[0]
        xs = torch.linspace(-1, 1, self.foveal[0], device=image.device)
        ys = torch.linspace(-1, 1, self.foveal[1], device=image.device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        xx = xx.unsqueeze(0).expand(b, -1, -1)
        yy = yy.unsqueeze(0).expand(b, -1, -1)
        half = (0.60 / scale.clamp(1.0, 2.0)).view(b, 1, 1)
        cx = center[:, 0].view(b, 1, 1) * 2 - 1
        cy = center[:, 1].view(b, 1, 1) * 2 - 1
        grid = torch.stack((cx + xx * half, cy + yy * half), dim=-1)
        return F.grid_sample(image, grid, mode="bilinear",
                             padding_mode="border", align_corners=True)

    def forward(self, image):
        p = F.interpolate(image, size=(self.peripheral[1], self.peripheral[0]),
                          mode="bilinear", align_corners=False)
        m = F.interpolate(image, size=(self.medium[1], self.medium[0]),
                          mode="bilinear", align_corners=False)
        pf = self.peripheral_net(p)
        mf = self.medium_net(m)
        center, scale = self.gaze(pf)
        ff = self.foveal_net(self.crop(image, center, scale))
        fused = self.fuse(torch.cat([pf, mf, ff, center, scale], dim=-1))
        return fused, {"center": center, "scale": scale}
