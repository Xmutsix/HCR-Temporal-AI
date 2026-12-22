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
                                      tuple(v["medium_size"]), tuple(v["foveal_size"]))
        self.temporal = TemporalTransformer(d, t["layers"], t["heads"],
                                            t["dropout"], t["sequence_length"])
        self.reasoner = LatentReasoner(d)
        self.world_model = WorldModelHead(d)
        self.policy = DiffusionActionPolicy(d, p["action_dim"], p["horizon"],
                                            p["diffusion_steps"])
        self.memory = deque(maxlen=t["sequence_length"])

    @torch.no_grad()
    def act(self, frame):
        feat, gaze = self.vision(frame)
        self.memory.append(feat)
        seq = torch.stack(list(self.memory), dim=1)
        temporal = self.temporal(seq)
        latent = self.reasoner(temporal)
        return {"actions": self.policy.sample(latent),
                "gaze": gaze, "predicted_state": self.world_model(latent)}
