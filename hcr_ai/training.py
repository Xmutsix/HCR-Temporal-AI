"""Memory-bounded trainer for HCR Temporal Agent v2."""
from __future__ import annotations

import os
import threading

import torch

from .dataset import iter_demo_paths, load_demo


def _as_chw(frames):
    return frames.permute(0, 3, 1, 2) if frames.ndim == 4 else frames


def build_clips(directory, sequence_length, horizon, max_demos=None):
    """Compatibility helper returning input windows and *future* action plans."""
    paths = list(iter_demo_paths(directory))
    if max_demos is not None:
        limit = max(0, int(max_demos))
        paths = paths[-limit:] if limit else []
    clips = []
    seq, future = int(sequence_length), int(horizon)
    for path in paths:
        demo = load_demo(path)
        frames = _as_chw(demo["frames"])
        keys = demo["keys"].float()
        count = int(frames.shape[0]) - seq - future + 1
        for start in range(max(0, count)):
            clips.append((frames[start:start + seq],
                          keys[start + seq:start + seq + future]))
    return clips


class BehavioralCloningTrainer:
    def __init__(self, agent, cfg, device):
        self.agent, self.cfg, self.device = agent, cfg, device
        learn = cfg["learning"]
        self.dataset_dir = cfg["dataset"]["dir"]
        self.seq = int(cfg["temporal"]["sequence_length"])
        self.horizon = int(cfg["policy"]["horizon"])
        self.batch = max(1, int(learn.get("batch_size", 1)))
        self.lr = float(learn.get("lr", 2e-4))
        self.save_every = max(1, int(learn.get("save_every_epochs", 1)))
        self.max_demos = learn.get("max_demos")
        self.checkpoint = learn.get("checkpoint") or os.path.join(
            learn.get("checkpoint_dir", "checkpoints"), "agent_temporal_v2.pt")
        self.grad_clip = float(learn.get("grad_clip", 1.0))

        if os.path.exists(self.checkpoint):
            state = torch.load(self.checkpoint, map_location=device, weights_only=False)
            agent.load_state_dict(state)
            print(f"[train] loaded v2 weights <- {self.checkpoint}")
        agent.to(device).train()
        self.opt = torch.optim.AdamW(
            agent.parameters(), lr=self.lr,
            weight_decay=float(learn.get("weight_decay", 1e-4)))
        self.pos_weight = None

    def _paths(self):
        paths = list(iter_demo_paths(self.dataset_dir))
        if self.max_demos is not None:
            limit = max(0, int(self.max_demos))
            paths = paths[-limit:] if limit else []
        return paths

    def _compute_pos_weight(self, paths):
        positives = torch.zeros(2, dtype=torch.float64)
        total = 0
        for path in paths:
            labels = load_demo(path)["keys"].to(torch.float64)
            positives += labels.sum(dim=0)
            total += labels.shape[0]
        if total == 0:
            return torch.ones(2, device=self.device)
        negatives = total - positives
        ratio = (negatives / positives.clamp_min(1.0)).clamp(0.5, 5.0)
        return ratio.to(device=self.device, dtype=torch.float32)

    def run(self, stop_event: threading.Event, max_epochs=None):
        paths = self._paths()
        if not paths:
            print("[train] no demo files found; nothing to train.")
            self.agent.eval()
            return
        self.pos_weight = self._compute_pos_weight(paths)
        print(f"[train] {len(paths)} demos; device={self.device}; "
              f"pedal pos_weight={self.pos_weight.tolist()}")
        epoch = 0
        while not stop_event.is_set():
            self.agent.train()
            total_loss, batches = 0.0, 0
            file_order = torch.randperm(len(paths)).tolist()
            for file_index in file_order:
                if stop_event.is_set():
                    break
                path = paths[file_index]
                demo = load_demo(path)
                frames = _as_chw(demo["frames"])
                keys = demo["keys"].float()
                n = int(frames.shape[0])
                clip_count = n - self.seq - self.horizon + 1
                if clip_count <= 0:
                    print(f"[train] skipped short demo: {path} "
                          f"({n} frames; need {self.seq + self.horizon})")
                    del demo, frames, keys
                    continue

                starts = torch.randperm(clip_count).tolist()
                for offset in range(0, clip_count, self.batch):
                    if stop_event.is_set():
                        break
                    batch_starts = starts[offset:offset + self.batch]
                    batch_frames = torch.stack([
                        frames[s:s + self.seq] for s in batch_starts
                    ]).to(self.device, non_blocking=True).float().div_(255.0)
                    batch_actions = torch.stack([
                        keys[s + self.seq:s + self.seq + self.horizon]
                        for s in batch_starts
                    ]).to(self.device, non_blocking=True)

                    self.opt.zero_grad(set_to_none=True)
                    latent, _ = self.agent(batch_frames)
                    loss = self.agent.policy.loss(
                        latent, batch_actions, pos_weight=self.pos_weight)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.agent.parameters(), self.grad_clip)
                    self.opt.step()
                    total_loss += float(loss.detach())
                    batches += 1
                    del batch_frames, batch_actions, latent, loss

                del demo, frames, keys
                if stop_event.is_set():
                    break

            if stop_event.is_set():
                break
            if batches == 0:
                print("[train] no usable demos: each demo needs at least "
                      f"{self.seq + self.horizon} frames. No checkpoint written.")
                self.agent.eval()
                return
            epoch += 1
            print(f"[train] epoch {epoch} loss {total_loss / batches:.5f}")
            if epoch % self.save_every == 0:
                self.save()
            if max_epochs is not None and epoch >= max_epochs:
                break

        if epoch:
            self.save()
        self.agent.eval()

    def save(self):
        os.makedirs(os.path.dirname(self.checkpoint) or ".", exist_ok=True)
        torch.save(self.agent.state_dict(), self.checkpoint)
        print(f"[train] saved v2 weights -> {self.checkpoint}")
