"""HCR Temporal Agent v2: visual encoder + temporal transformer + action horizon."""
from collections import deque

import torch
from torch import nn

from .vision import FoveatedEncoder
from .temporal import TemporalTransformer
from .policy import TemporalActionPolicy


class HCRTemporalAgent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        v, t, p = cfg["vision"], cfg["temporal"], cfg["policy"]
        d = int(v["feature_dim"])
        self.vision = FoveatedEncoder(
            d, tuple(v["peripheral_size"]), tuple(v["medium_size"]),
            tuple(v["foveal_size"]), v["gaze_radius"],
            v["gaze_min_scale"], v["gaze_max_scale"])
        self.temporal = TemporalTransformer(
            d, int(t["layers"]), int(t["heads"]),
            float(t["dropout"]), int(t["sequence_length"]))
        self.policy = TemporalActionPolicy(
            d, int(p["action_dim"]), int(p["horizon"]),
            float(t["dropout"]))
        self.memory = deque(maxlen=int(t["sequence_length"]))

    def reset(self):
        """Clear short-term visual memory at the start of a new race."""
        self.memory.clear()

    def encode_sequence(self, frames):
        if frames.ndim != 5:
            raise ValueError("frames must have shape (batch, time, 3, height, width)")
        batch, steps = frames.shape[:2]
        features, gaze = self.vision(frames.flatten(0, 1))
        return features.view(batch, steps, -1), gaze

    def forward(self, frames):
        """Training path: past frames -> latent at final frame, plus gaze outputs."""
        features, gaze = self.encode_sequence(frames)
        latent = self.temporal(features)
        return latent, gaze

    @torch.no_grad()
    def act(self, frame):
        """Consume one frame and return deterministic next-horizon pedal scores."""
        feature, gaze = self.vision(frame)
        self.memory.append(feature)
        sequence = torch.stack(list(self.memory), dim=1)
        latent = self.temporal(sequence)
        return {
            "actions": self.policy.sample(latent),
            "gaze": gaze,
        }

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())
