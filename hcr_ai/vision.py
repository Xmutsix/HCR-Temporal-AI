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

class SpatialSoftmax(nn.Module):
    """Summarise a feature map as where each feature is (x, y) and how strong it is.

    Global average pooling keeps only the strength, so nothing after it can tell
    where the car or the ground is, and the gaze controller cannot learn to aim.
    """
    def forward(self, x):
        h, w = x.shape[-2:]
        weights = x.flatten(2).softmax(dim=-1).view_as(x)
        xs = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype)
        ys = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype)
        return torch.cat([weights.sum(2) @ xs, weights.sum(3) @ ys,
                          x.mean(dim=(2, 3))], dim=-1)

class GazeController(nn.Module):
    def __init__(self, feature_dim=256, min_scale=1.0, max_scale=2.0):
        super().__init__()
        self.min_scale, self.max_scale = min_scale, max_scale
        self.net = nn.Sequential(nn.Linear(feature_dim, 128), nn.SiLU(),
                                 nn.Linear(128, 3))

    def forward(self, context):
        raw = self.net(context)
        center = torch.sigmoid(raw[:, :2])
        scale = self.min_scale + (self.max_scale - self.min_scale) * torch.sigmoid(raw[:, 2:3])
        return center, scale

class FoveatedEncoder(nn.Module):
    def __init__(self, feature_dim=256, peripheral=(160, 90),
                 medium=(320, 180), foveal=(192, 192), gaze_radius=0.18,
                 gaze_min_scale=1.0, gaze_max_scale=2.0):
        super().__init__()
        self.peripheral, self.medium, self.foveal = peripheral, medium, foveal
        self.gaze_radius = gaze_radius
        self.peripheral_net = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), SpatialSoftmax(),
            nn.Linear(64 * 3, feature_dim), nn.LayerNorm(feature_dim))
        self.medium_net = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), SpatialSoftmax(),
            nn.Linear(64 * 3, feature_dim), nn.LayerNorm(feature_dim))
        self.foveal_net = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 96),
            SpatialSoftmax(), nn.Linear(96 * 3, feature_dim),
            nn.LayerNorm(feature_dim))
        self.gaze = GazeController(feature_dim, gaze_min_scale, gaze_max_scale)
        self.fuse = nn.Sequential(nn.Linear(feature_dim * 3 + 3, feature_dim),
                                  nn.LayerNorm(feature_dim), nn.SiLU())

    def fovea_window(self, image, center, scale):
        """Return the fovea centre and half-size as fractions of the frame.

        The window has the same shape in pixels as the foveal input, so the car is
        not stretched, and it is shifted to stay on screen near the edges.
        """
        h, w = image.shape[-2:]
        half_w = self.gaze_radius / scale
        half_h = half_w * (w / h) * (self.foveal[1] / self.foveal[0])
        half = torch.cat([half_w, half_h], dim=-1)
        margin = half.clamp(max=0.5)
        return torch.minimum(torch.maximum(center, margin), 1 - margin), half

    def crop(self, image, center, half):
        b = image.shape[0]
        xs = torch.linspace(-1, 1, self.foveal[0], device=image.device)
        ys = torch.linspace(-1, 1, self.foveal[1], device=image.device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        xx = xx.unsqueeze(0).expand(b, -1, -1)
        yy = yy.unsqueeze(0).expand(b, -1, -1)
        # Fractions of the frame [0, 1] -> grid_sample coordinates [-1, 1].
        cx, cy = (center * 2 - 1).view(b, 2, 1, 1).unbind(1)
        half_x, half_y = (half * 2).view(b, 2, 1, 1).unbind(1)
        grid = torch.stack((cx + xx * half_x, cy + yy * half_y), dim=-1)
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
        center, half = self.fovea_window(image, center, scale)
        ff = self.foveal_net(self.crop(image, center, half))
        fused = self.fuse(torch.cat([pf, mf, ff, center, scale], dim=-1))
        return fused, {"center": center, "scale": scale}
