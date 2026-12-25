"""Instrumented, memory-bounded trainer for HCR Temporal Agent v2."""
from __future__ import annotations

import os
import tempfile
import threading
import time

import torch

from .dataset import iter_demo_paths, load_demo, load_demo_labels


def _as_chw(frames):
    return frames.permute(0, 3, 1, 2) if frames.ndim == 4 else frames


class TrainingLog:
    """Timestamped, flushed console + file logger for diagnosing slow training."""
    def __init__(self, path):
        self.path = os.path.abspath(os.path.expandvars(str(path)))
        self.lock = threading.Lock()
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.file = open(self.path, "a", encoding="utf-8", buffering=1)

    def write(self, message):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        with self.lock:
            print(line, flush=True)
            self.file.write(line + "\n")
            self.file.flush()

    def close(self):
        with self.lock:
            if not self.file.closed:
                self.file.close()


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
        log_path = learn.get("log_file") or os.path.join(
            tempfile.gettempdir(), "hcr_training.log")
        self.logger = TrainingLog(log_path)
        self.global_step = 0

        self._log(
            f"TRAINER INIT device={self.device}; batch={self.batch}; "
            f"sequence={self.seq}; horizon={self.horizon}; lr={self.lr}; "
            f"checkpoint={self.checkpoint}; log={self.logger.path}")

        if os.path.exists(self.checkpoint):
            started = time.perf_counter()
            self._log(f"CHECKPOINT LOAD START path={self.checkpoint}")
            state = torch.load(self.checkpoint, map_location=device, weights_only=False)
            agent.load_state_dict(state)
            self._log(
                f"CHECKPOINT LOAD DONE seconds={time.perf_counter() - started:.2f}")

        agent.to(device).train()
        started = time.perf_counter()
        self.opt = torch.optim.AdamW(
            agent.parameters(), lr=self.lr,
            weight_decay=float(learn.get("weight_decay", 1e-4)))
        self._log(f"OPTIMIZER READY seconds={time.perf_counter() - started:.3f}")
        self.pos_weight = None

    def _log(self, message):
        self.logger.write(message)

    def _paths(self):
        paths = list(iter_demo_paths(self.dataset_dir))
        if self.max_demos is not None:
            limit = max(0, int(self.max_demos))
            paths = paths[-limit:] if limit else []
        return paths

    def _compute_pos_weight(self, paths, stop_event):
        started = time.perf_counter()
        self._log(f"CLASS BALANCE START demos={len(paths)} (labels only; no image decode)")
        positives = torch.zeros(2, dtype=torch.float64)
        total = 0
        for index, path in enumerate(paths, 1):
            if stop_event.is_set():
                break
            load_started = time.perf_counter()
            labels = load_demo_labels(path).to(torch.float64)
            positives += labels.sum(dim=0)
            total += labels.shape[0]
            self._log(
                f"CLASS BALANCE demo={index}/{len(paths)} "
                f"frames={labels.shape[0]} load={time.perf_counter() - load_started:.2f}s "
                f"file={os.path.basename(path)}")
        if total == 0:
            result = torch.ones(2, device=self.device)
        else:
            negatives = total - positives
            ratio = (negatives / positives.clamp_min(1.0)).clamp(0.5, 5.0)
            result = ratio.to(device=self.device, dtype=torch.float32)
        self._log(
            f"CLASS BALANCE DONE frames={total}; pos_weight={result.tolist()}; "
            f"seconds={time.perf_counter() - started:.2f}")
        return result

    def run(self, stop_event: threading.Event, max_epochs=None):
        run_started = time.perf_counter()
        try:
            self._log("TRAIN THREAD ENTERED")
            paths = self._paths()
            if not paths:
                self._log(f"NO DEMOS FOUND directory={self.dataset_dir}")
                self.agent.eval()
                return

            self._log(f"DATASET FOUND demos={len(paths)} directory={self.dataset_dir}")
            self.pos_weight = self._compute_pos_weight(paths, stop_event)
            if stop_event.is_set():
                self._log("STOP REQUESTED during class-balance scan")
                self.agent.eval()
                return

            self._log(
                f"TRAIN START demos={len(paths)} device={self.device}; "
                f"pedal pos_weight={self.pos_weight.tolist()}")
            epoch = 0
            while not stop_event.is_set():
                epoch_started = time.perf_counter()
                self.agent.train()
                total_loss, batches = 0.0, 0
                file_order = torch.randperm(len(paths)).tolist()
                self._log(f"EPOCH {epoch + 1} START demo_order_ready={len(file_order)}")

                for file_position, file_index in enumerate(file_order, 1):
                    if stop_event.is_set():
                        break
                    path = paths[file_index]
                    load_started = time.perf_counter()
                    self._log(
                        f"DEMO LOAD START epoch={epoch + 1} "
                        f"demo={file_position}/{len(file_order)} file={os.path.basename(path)}")
                    demo = load_demo(path)
                    frames = _as_chw(demo["frames"])
                    keys = demo["keys"].float()
                    n = int(frames.shape[0])
                    load_seconds = time.perf_counter() - load_started
                    clip_count = n - self.seq - self.horizon + 1
                    self._log(
                        f"DEMO LOAD DONE frames={n}; clips={max(0, clip_count)}; "
                        f"decode_seconds={load_seconds:.2f}; "
                        f"shape={tuple(frames.shape)}")

                    if clip_count <= 0:
                        self._log(
                            f"DEMO SKIPPED file={os.path.basename(path)} "
                            f"frames={n}; required={self.seq + self.horizon}")
                        del demo, frames, keys
                        continue

                    shuffle_started = time.perf_counter()
                    starts = torch.randperm(clip_count).tolist()
                    shuffle_seconds = time.perf_counter() - shuffle_started
                    self._log(
                        f"CLIP SHUFFLE count={clip_count}; seconds={shuffle_seconds:.2f}")
                    demo_batches = (clip_count + self.batch - 1) // self.batch

                    for offset in range(0, clip_count, self.batch):
                        if stop_event.is_set():
                            break
                        step_started = time.perf_counter()
                        batch_starts = starts[offset:offset + self.batch]

                        prep_started = time.perf_counter()
                        batch_frames = torch.stack([
                            frames[s:s + self.seq] for s in batch_starts
                        ]).to(self.device, non_blocking=True).float().div_(255.0)
                        batch_actions = torch.stack([
                            keys[s + self.seq:s + self.seq + self.horizon]
                            for s in batch_starts
                        ]).to(self.device, non_blocking=True)
                        prep_seconds = time.perf_counter() - prep_started

                        self.opt.zero_grad(set_to_none=True)
                        use_cuda_timing = self.device.type == "cuda"
                        if use_cuda_timing:
                            forward_begin = torch.cuda.Event(enable_timing=True)
                            forward_end = torch.cuda.Event(enable_timing=True)
                            backward_begin = torch.cuda.Event(enable_timing=True)
                            backward_end = torch.cuda.Event(enable_timing=True)
                            optimizer_begin = torch.cuda.Event(enable_timing=True)
                            optimizer_end = torch.cuda.Event(enable_timing=True)
                            forward_begin.record()
                        else:
                            forward_started = time.perf_counter()

                        latent, _ = self.agent(batch_frames)
                        loss = self.agent.policy.loss(
                            latent, batch_actions, pos_weight=self.pos_weight)
                        if use_cuda_timing:
                            forward_end.record()
                            backward_begin.record()
                        else:
                            forward_seconds = time.perf_counter() - forward_started
                            backward_started = time.perf_counter()

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            self.agent.parameters(), self.grad_clip)
                        if use_cuda_timing:
                            backward_end.record()
                            optimizer_begin.record()
                        else:
                            backward_seconds = time.perf_counter() - backward_started
                            optimizer_started = time.perf_counter()

                        self.opt.step()
                        if use_cuda_timing:
                            optimizer_end.record()
                            torch.cuda.synchronize(self.device)
                            forward_seconds = forward_begin.elapsed_time(forward_end) / 1000.0
                            backward_seconds = backward_begin.elapsed_time(backward_end) / 1000.0
                            optimizer_seconds = optimizer_begin.elapsed_time(optimizer_end) / 1000.0
                        else:
                            optimizer_seconds = time.perf_counter() - optimizer_started

                        step_seconds = time.perf_counter() - step_started
                        loss_value = float(loss.detach().item())
                        self.global_step += 1
                        total_loss += loss_value
                        batches += 1
                        steps_per_sec = 1.0 / max(step_seconds, 1e-9)
                        memory = ""
                        if self.device.type == "cuda":
                            memory = (
                                f"; vram={torch.cuda.memory_allocated(self.device) / 2**30:.2f}GiB/"
                                f"{torch.cuda.max_memory_allocated(self.device) / 2**30:.2f}GiB peak")
                        self._log(
                            f"STEP {self.global_step} epoch={epoch + 1} "
                            f"demo={file_position}/{len(file_order)} "
                            f"batch={offset // self.batch + 1}/{demo_batches} "
                            f"loss={loss_value:.6f}; "
                            f"prep={prep_seconds:.3f}s forward={forward_seconds:.3f}s "
                            f"backward={backward_seconds:.3f}s "
                            f"optimizer={optimizer_seconds:.3f}s "
                            f"total={step_seconds:.3f}s ({steps_per_sec:.2f} steps/s)"
                            f"{memory}")
                        del batch_frames, batch_actions, latent, loss

                    del demo, frames, keys
                    if stop_event.is_set():
                        break

                if stop_event.is_set():
                    break
                if batches == 0:
                    self._log(
                        f"NO USABLE DEMOS: each demo needs at least "
                        f"{self.seq + self.horizon} frames. No checkpoint written.")
                    self.agent.eval()
                    return
                epoch += 1
                self._log(
                    f"EPOCH {epoch} DONE avg_loss={total_loss / batches:.6f}; "
                    f"steps={batches}; seconds={time.perf_counter() - epoch_started:.2f}; "
                    f"total_steps={self.global_step}")
                if epoch % self.save_every == 0:
                    self.save()
                if max_epochs is not None and epoch >= max_epochs:
                    break

            if epoch:
                self.save()
            self.agent.eval()
            self._log(
                f"TRAIN EXIT epochs={epoch}; steps={self.global_step}; "
                f"seconds={time.perf_counter() - run_started:.2f}; "
                f"stop_requested={stop_event.is_set()}")
        except Exception as exc:
            self._log(f"TRAIN FATAL {type(exc).__name__}: {exc}")
            raise
        finally:
            self.logger.close()

    def save(self):
        started = time.perf_counter()
        os.makedirs(os.path.dirname(self.checkpoint) or ".", exist_ok=True)
        torch.save(self.agent.state_dict(), self.checkpoint)
        self._log(
            f"CHECKPOINT SAVED path={self.checkpoint}; "
            f"seconds={time.perf_counter() - started:.2f}")
