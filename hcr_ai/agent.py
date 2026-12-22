from collections import deque
import torch
from torch import nn
from .vision import FoveatedEncoder
from .temporal import TemporalTransformer
from .cognition import LatentReasoner, WorldModelHead
from .policy import DiffusionActionPolicy

class HCRTemporalAgent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        v, t, p = cfg["vision"], cfg["temporal"], cfg["policy"]
        d = v["feature_dim"]
        self.vision = FoveatedEncoder(d, tuple(v["peripheral_size"]),
                                      tuple(v["medium_size"]), tuple(v["foveal_size"]),
                                      v["gaze_radius"], v["gaze_min_scale"],
                                      v["gaze_max_scale"])
        self.temporal = TemporalTransformer(d, t["layers"], t["heads"],
                                            t["dropout"], t["sequence_length"])
        self.reasoner = LatentReasoner(d)
        self.world_model = WorldModelHead(d)
        self.policy = DiffusionActionPolicy(d, p["action_dim"], p["horizon"],
                                            p["diffusion_steps"])
        self.memory = deque(maxlen=t["sequence_length"])

    def reset(self):
        """Forget the previous race. Call at the start of every episode."""
        self.memory.clear()

    def forward(self, frames):
        """Training path: (batch, time, 3, H, W) -> latent of the last step, gaze.

        Gives the same latent as calling `act` frame by frame, but with gradients.
        """
        b, t = frames.shape[:2]
        features, gaze = self.vision(frames.flatten(0, 1))
        return self.reasoner(self.temporal(features.view(b, t, -1))), gaze

    @torch.no_grad()
    def act(self, frame):
        feat, gaze = self.vision(frame)
        self.memory.append(feat)
        seq = torch.stack(list(self.memory), dim=1)
        temporal = self.temporal(seq)
        latent = self.reasoner(temporal)
        return {"actions": self.policy.sample(latent),
                "gaze": gaze, "predicted_state": self.world_model(latent)}
