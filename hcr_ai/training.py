"""Memory-bounded behavioral-cloning trainer.

Demo files are loaded one at a time. Clips are assembled only for the current
mini-batch, and uint8 frames are converted to float on the target device. This
avoids keeping every overlapping clip and every demo's float32 copy in RAM.
"""
from __future__ import annotations

import os
import threading

import torch

from .dataset import iter_demo_paths, load_demo


def build_clips(directory, sequence_length, horizon, max_demos=None):
    """Compatibility helper for small tests/tools.

    The production trainer below does not use this function: it streams one demo
    file at a time to keep memory bounded. This helper is intentionally simple.
    """
    paths = list(iter_demo_paths(directory))
    if max_demos is not None:
        limit = max(0, int(max_demos))
        paths = paths[-limit:] if limit else []
    clips = []
    for path in paths:
        demo = load_demo(path)
        frames = demo["frames"]
        if frames.ndim == 4:
            frames = frames.permute(0, 3, 1, 2)
        keys = demo["keys"].float()
        for start in range(max(0, int(frames.shape[0]) - sequence_length + 1)):
            plan = keys[start + sequence_length - 1].unsqueeze(0).expand(
                horizon, -1).clone()
            clips.append((frames[start:start + sequence_length], plan))
    return clips


class BehavioralCloningTrainer:
    def __init__(self, agent, cfg, device):
        self.agent = agent
        self.cfg = cfg
        self.device = device
        learn = cfg["learning"]
        self.dataset_dir = cfg["dataset"]["dir"]
        self.seq = int(cfg["temporal"]["sequence_length"])
        self.horizon = int(cfg["policy"]["horizon"])
        self.batch = max(1, int(learn.get("batch_size", 1)))
        self.lr = float(learn.get("lr", 1e-3))
        self.save_every = max(1, int(learn.get("save_every_epochs", 1)))
        self.max_demos = learn.get("max_demos", None)
        self.checkpoint = learn.get("checkpoint") or os.path.join(
            learn.get("checkpoint_dir", "checkpoints"), "agent_bc.pt")

        if os.path.exists(self.checkpoint):
            state = torch.load(self.checkpoint, map_location=device, weights_only=False)
            agent.load_state_dict(state)
            print(f"[train] loaded weights <- {self.checkpoint}")
        agent.to(device).train()
        # Exclude the world model: it has no training objective yet.
        self.params = [p for n, p in agent.named_parameters()
                       if not n.startswith("world_model")]
        self.opt = torch.optim.AdamW(self.params, lr=self.lr)

    def _paths(self):
        paths = list(iter_demo_paths(self.dataset_dir))
        if self.max_demos is not None:
            limit = max(0, int(self.max_demos))
            paths = paths[-limit:] if limit else []
        return paths

    def run(self, stop_event: threading.Event, max_epochs=None):
        paths = self._paths()
        if not paths:
            print("[train] no demo files found; nothing to train. "
                  "No checkpoint was written.")
            self.agent.eval()
            return

        print(f"[train] {len(paths)} demo files found; training on {self.device}")
        epoch = 0
        while not stop_event.is_set():
            self.agent.train()
            total, count = 0.0, 0
            # Shuffle file order each epoch, but hold only one decoded demo in RAM.
            file_order = torch.randperm(len(paths)).tolist()
            for file_index in file_order:
                if stop_event.is_set():
                    break
                demo = load_demo(paths[file_index])
                frames = demo["frames"]
                if frames.ndim == 4:
                    # Keep this as a view; making the entire demo contiguous here
                    # would duplicate its full decoded frame storage in RAM.
                    frames = frames.permute(0, 3, 1, 2)
                keys = demo["keys"].float()
                n = int(frames.shape[0])
                clip_count = n - self.seq + 1
                if clip_count <= 0:
                    print(f"[train] skipped short demo: {paths[file_index]}")
                    del demo, frames, keys
                    continue

                starts = torch.randperm(clip_count).tolist()
                for offset in range(0, clip_count, self.batch):
                    if stop_event.is_set():
                        break
                    batch_starts = starts[offset:offset + self.batch]
                    batch_frames = torch.stack(
                        [frames[start:start + self.seq] for start in batch_starts]
                    ).to(self.device, non_blocking=True).float().div_(255.0)
                    batch_plans = torch.stack([
                        keys[start + self.seq - 1].unsqueeze(0).expand(self.horizon, -1)
                        for start in batch_starts
                    ]).to(self.device, non_blocking=True)

                    latent, _ = self.agent(batch_frames)
                    loss = self.agent.policy.loss(latent, batch_plans)
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                    self.opt.step()
                    batch_size = len(batch_starts)
                    total += loss.item() * batch_size
                    count += batch_size
                    del batch_frames, batch_plans, latent, loss

                del demo, frames, keys
                if stop_event.is_set():
                    break

            if count == 0:
                if stop_event.is_set():
                    break
                print("[train] no usable demos: each file must contain at least "
                      f"{self.seq} frames. No checkpoint was written.")
                self.agent.eval()
                return

            epoch += 1
            print(f"[train] epoch {epoch} loss {total / count:.4f}")
            if epoch % self.save_every == 0:
                self.save()
            if max_epochs is not None and epoch >= max_epochs:
                break

        self.save()
        self.agent.eval()

    def save(self):
        os.makedirs(os.path.dirname(self.checkpoint) or ".", exist_ok=True)
        torch.save(self.agent.state_dict(), self.checkpoint)
        print(f"[train] saved weights -> {self.checkpoint}")
