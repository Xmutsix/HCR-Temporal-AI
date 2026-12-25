"""Behavioral-cloning training, shared by the hotkey trainer and train_bc.py.

No rewards, no environment model: we only have (frame, keystate) demos recorded
in RECORD mode. The policy is trained to reproduce the human's key presses from a
short history of frames. Understanding of the car's physics is expected to emerge
from many varied demos, not from hand-coded rules.

Runs on whatever device the agent is on (CUDA if available), so training is fast
on the RTX 3060. The trainer loads the latest checkpoint before training and
saves after every epoch, so stopping and restarting continues where it left off.
"""
from __future__ import annotations

import os
import threading

import torch

from .dataset import iter_demo_paths, load_demo


def build_clips(directory, sequence_length, horizon, max_demos=None):
    """Slide a window of `sequence_length` frames over every demo; the target is
    the keystate at the last frame, repeated across the policy horizon."""
    paths = iter_demo_paths(directory)
    if max_demos is not None:
        paths = sorted(paths)[-int(max_demos):]
    clips = []
    for path in paths:
        demo = load_demo(path)
        # Keep the complete demo in uint8 on CPU. Converting every frame to
        # float32 here multiplies dataset RAM usage by 4 before batching.
        frames = demo["frames"]
        if frames.dim() == 4:
            frames = frames.permute(0, 3, 1, 2)          # (N,3,H,W)
        keys = demo["keys"].float()                      # (N,2)
        n = frames.shape[0]
        if n < sequence_length:
            continue
        for s in range(0, n - sequence_length + 1):
            clip = frames[s:s + sequence_length]
            target = keys[s + sequence_length - 1]
            plan = target.unsqueeze(0).expand(horizon, -1).clone()  # (horizon,2)
            clips.append((clip, plan))
    return clips


class BehavioralCloningTrainer:
    def __init__(self, agent, cfg, device):
        self.agent = agent
        self.cfg = cfg
        self.device = device
        learn = cfg["learning"]
        self.dataset_dir = cfg["dataset"]["dir"]
        self.seq = cfg["temporal"]["sequence_length"]
        self.horizon = cfg["policy"]["horizon"]
        self.batch = int(learn.get("batch_size", 8))
        self.lr = float(learn.get("lr", 1e-3))
        self.save_every = int(learn.get("save_every_epochs", 1))
        self.max_demos = learn.get("max_demos", None)
        self.checkpoint = learn.get("checkpoint") or os.path.join(
            learn.get("checkpoint_dir", "checkpoints"), "agent_bc.pt")

        if os.path.exists(self.checkpoint):
            agent.load_state_dict(torch.load(self.checkpoint, map_location=device))
            print(f"[train] loaded weights <- {self.checkpoint}")
        agent.to(device).train()
        # Exclude the world model: it has no training objective yet (see test_agent).
        self.params = [p for n, p in agent.named_parameters()
                       if not n.startswith("world_model")]
        self.opt = torch.optim.AdamW(self.params, lr=self.lr)

    def run(self, stop_event: threading.Event, max_epochs=None):
        clips = build_clips(self.dataset_dir, self.seq, self.horizon, self.max_demos)
        if not clips:
            print("[train] no demos found; nothing to train. Stopping.")
            self.save()
            self.agent.eval()
            return
        print(f"[train] {len(clips)} clips loaded; training on {self.device}")
        epoch = 0
        while not stop_event.is_set():
            self.agent.train()
            order = torch.randperm(len(clips))
            total, cnt = 0.0, 0
            for i in range(0, len(order), self.batch):
                idx = order[i:i + self.batch]
                if stop_event.is_set():
                    break
                frames = torch.stack([clips[j][0] for j in idx]).to(
                    self.device, non_blocking=True).float().div_(255.0)
                plans = torch.stack([clips[j][1] for j in idx]).to(
                    self.device, non_blocking=True)
                latent, _ = self.agent(frames)
                loss = self.agent.policy.loss(latent, plans)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                self.opt.step()
                total += loss.item() * len(idx)
                cnt += len(idx)
            if stop_event.is_set():
                break
            epoch += 1
            print(f"[train] epoch {epoch} loss {total / max(cnt, 1):.4f}")
            if epoch % self.save_every == 0:
                self.save()
            if max_epochs and epoch >= max_epochs:
                break
        self.save()
        # The same agent instance returns to inference after training stops.
        self.agent.eval()

    def save(self):
        os.makedirs(os.path.dirname(self.checkpoint) or ".", exist_ok=True)
        torch.save(self.agent.state_dict(), self.checkpoint)
        print(f"[train] saved weights -> {self.checkpoint}")
