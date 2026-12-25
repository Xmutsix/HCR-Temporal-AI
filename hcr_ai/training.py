"""Instrumented, memory-bounded trainer for HCR Temporal Agent v2."""
from __future__ import annotations

import os
import random
import tempfile
import threading
import time

import torch.nn.functional as F

import torch

from .dataset import iter_demo_paths, load_demo, load_demo_labels
from .checkpoint import load_checkpoint, save_checkpoint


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
        self.batch = max(1, int(learn.get("batch_size", 4)))
        self.lr = float(learn.get("lr", 2e-4))
        self.save_every = max(1, int(learn.get("save_every_epochs", 1)))
        self.save_every_steps = max(0, int(learn.get("save_every_steps", 500)))
        self.max_demos = learn.get("max_demos")
        self.validation_fraction = float(learn.get("validation_fraction", 0.15))
        self.validation_seed = int(learn.get("validation_seed", 42))
        amp_mode = str(learn.get("amp", "auto")).lower()
        self.amp_enabled = self.device.type == "cuda" and amp_mode != "off"
        self.amp_dtype = torch.float16
        if self.amp_enabled and amp_mode in ("auto", "bf16") and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        elif self.amp_enabled and amp_mode == "bf16":
            self._amp_fallback = "bf16 unsupported; using fp16"
        else:
            self._amp_fallback = None
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_enabled and self.amp_dtype == torch.float16)
        self.resume_payload = None
        self.checkpoint = learn.get("checkpoint") or os.path.join(
            learn.get("checkpoint_dir", "checkpoints"), "agent_temporal_v2.pt")
        self.grad_clip = float(learn.get("grad_clip", 1.0))
        log_path = learn.get("log_file") or os.path.join(
            tempfile.gettempdir(), "hcr_training.log")
        self.logger = TrainingLog(log_path)
        self.global_step = 0

        amp_name = str(self.amp_dtype).replace("torch.", "") if self.amp_enabled else "off"
        self._log(
            f"TRAINER INIT device={self.device}; batch={self.batch}; amp={amp_name}; "
            f"sequence={self.seq}; horizon={self.horizon}; lr={self.lr}; "
            f"checkpoint={self.checkpoint}; log={self.logger.path}")
        if getattr(self, "_amp_fallback", None):
            self._log(f"AMP WARNING {self._amp_fallback}")

        if (os.path.exists(self.checkpoint) or os.path.exists(self.checkpoint + ".tmp")\n                or os.path.exists(self.checkpoint + ".bak")):
            started = time.perf_counter()
            self._log(f"CHECKPOINT LOAD START path={self.checkpoint}")
            state, loaded_path, load_error = load_checkpoint(self.checkpoint, map_location=device)
            if state is not None:
                if isinstance(state, dict) and "model_state" in state:
                    agent.load_state_dict(state["model_state"])
                    self.resume_payload = state
                    self.global_step = int(state.get("global_step", 0))
                else:
                    # Backward compatibility with checkpoints containing a raw state_dict.
                    agent.load_state_dict(state)
                self._log(
                    f"CHECKPOINT LOAD DONE source={loaded_path}; "
                    f"seconds={time.perf_counter() - started:.2f}; "
                    f"resume_step={self.global_step}")
            else:
                self._log(
                    "CHECKPOINT RECOVERY FAILED: starting from fresh model weights; "
                    f"training demos remain untouched; error={load_error}")

        agent.to(device).train()
        started = time.perf_counter()
        self.opt = torch.optim.AdamW(
            agent.parameters(), lr=self.lr,
            weight_decay=float(learn.get("weight_decay", 1e-4)))
        if self.resume_payload and self.resume_payload.get("optimizer_state"):
            try:
                self.opt.load_state_dict(self.resume_payload["optimizer_state"])
                self._log("OPTIMIZER STATE RESTORED")
            except Exception as exc:
                self._log(f"OPTIMIZER RESTORE WARNING {type(exc).__name__}: {exc}")
        if self.resume_payload and self.scaler.is_enabled() and self.resume_payload.get("scaler_state"):
            self.scaler.load_state_dict(self.resume_payload["scaler_state"])
            self._log("AMP SCALER STATE RESTORED")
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

    def _split_paths(self, paths):
        """Hold out complete human demos so adjacent overlapping clips cannot leak."""
        human = [p for p in paths if os.path.basename(p).lower().startswith("human_")]
        if len(human) < 4 or self.validation_fraction <= 0:
            self._log(
                f"VALIDATION DISABLED human_demos={len(human)} "
                f"fraction={self.validation_fraction:.3f}; need at least 4 human demos")
            return paths, []
        count = max(1, int(round(len(human) * self.validation_fraction)))
        count = min(count, len(human) - 2)
        rng = random.Random(self.validation_seed)
        held_out = set(rng.sample(human, count))
        train_paths = [p for p in paths if p not in held_out]
        val_paths = sorted(held_out)
        self._log(
            f"DATASET SPLIT train={len(train_paths)} validation={len(val_paths)} "
            f"(held out whole human demos; seed={self.validation_seed})")
        return train_paths, val_paths

    @torch.inference_mode()
    def _validate(self, paths):
        """Evaluate future-pedal prediction on demos never used for gradient updates."""
        if not paths:
            return
        self.agent.eval()
        loss_sum, sample_count = 0.0, 0
        tp = torch.zeros(2, dtype=torch.float64)
        fp = torch.zeros(2, dtype=torch.float64)
        fn = torch.zeros(2, dtype=torch.float64)
        actual = torch.zeros(2, dtype=torch.float64)
        predicted = torch.zeros(2, dtype=torch.float64)

        for path in paths:
            demo = load_demo(path)
            frames = _as_chw(demo["frames"])
            keys = demo["keys"].float()
            count = int(frames.shape[0]) - self.seq - self.horizon + 1
            if count <= 0:
                continue
            for offset in range(0, count, self.batch):
                starts = list(range(offset, min(offset + self.batch, count)))
                batch_frames = torch.stack([
                    frames[i:i + self.seq] for i in starts
                ]).to(self.device, non_blocking=True).float().div_(255.0)
                batch_actions = torch.stack([
                    keys[i + self.seq:i + self.seq + self.horizon]
                    for i in starts
                ]).to(self.device, non_blocking=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled
                ):
                    latent, _ = self.agent(batch_frames)
                    logits = self.agent.policy(latent)
                    loss = F.binary_cross_entropy_with_logits(
                        logits, batch_actions.to(dtype=logits.dtype),
                        pos_weight=self.pos_weight.to(dtype=logits.dtype))
                probs = torch.sigmoid(logits)
                pred = probs >= 0.5
                target = batch_actions >= 0.5
                dims = (0, 1)
                tp += (pred & target).sum(dim=dims).double().cpu()
                fp += (pred & ~target).sum(dim=dims).double().cpu()
                fn += (~pred & target).sum(dim=dims).double().cpu()
                actual += target.sum(dim=dims).double().cpu()
                predicted += pred.sum(dim=dims).double().cpu()
                loss_sum += float(loss.item()) * len(starts)
                sample_count += len(starts)
                del batch_frames, batch_actions, logits, probs, loss

        if sample_count == 0:
            self._log("VALIDATION SKIPPED: no usable validation clips")
            return
        avg_loss = loss_sum / sample_count
        metrics = []
        for index, name in enumerate(("gas", "brake")):
            precision = tp[index] / (tp[index] + fp[index]).clamp_min(1.0)
            recall = tp[index] / (tp[index] + fn[index]).clamp_min(1.0)
            f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
            actual_rate = actual[index] / (sample_count * self.horizon)
            predicted_rate = predicted[index] / (sample_count * self.horizon)
            metrics.append(
                f"{name}[P={precision.item():.3f},R={recall.item():.3f},"
                f"F1={f1.item():.3f},true={actual_rate.item():.3f},"
                f"pred={predicted_rate.item():.3f}]")
        self._log(
            f"VALIDATION loss={avg_loss:.6f}; clips={sample_count}; "
            + " ".join(metrics))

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
        rates = (positives / max(total, 1)).tolist()
        self._log(
            f"CLASS BALANCE DONE frames={total}; gas_rate={rates[0]:.4f}; "
            f"brake_rate={rates[1]:.4f}; pos_weight={result.tolist()}; "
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

            train_paths, val_paths = self._split_paths(paths)
            self._log(
                f"DATASET FOUND total={len(paths)} train={len(train_paths)} "
                f"validation={len(val_paths)} directory={self.dataset_dir}")
            self.pos_weight = self._compute_pos_weight(train_paths, stop_event)
            if stop_event.is_set():
                self._log("STOP REQUESTED during class-balance scan")
                self.agent.eval()
                return

            self._log(
                f"TRAIN START demos={len(train_paths)} validation={len(val_paths)} "
                f"device={self.device}; pedal pos_weight={self.pos_weight.tolist()}")
            epoch = 0
            while not stop_event.is_set():
                epoch_started = time.perf_counter()
                self.agent.train()
                total_loss, batches = 0.0, 0
                file_order = torch.randperm(len(train_paths)).tolist()
                self._log(f"EPOCH {epoch + 1} START demo_order_ready={len(file_order)}")

                for file_position, file_index in enumerate(file_order, 1):
                    if stop_event.is_set():
                        break
                    path = train_paths[file_index]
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
                        # Mixed precision reduces activation memory and uses Tensor Cores
                        # on supported NVIDIA GPUs. BF16 is preferred when available.
                        with torch.autocast(
                            device_type=self.device.type,
                            dtype=self.amp_dtype,
                            enabled=self.amp_enabled
                        ):
                            latent, _ = self.agent(batch_frames)
                            loss = self.agent.policy.loss(
                                latent, batch_actions, pos_weight=self.pos_weight)

                        if self.scaler.is_enabled():
                            self.scaler.scale(loss).backward()
                            self.scaler.unscale_(self.opt)
                            torch.nn.utils.clip_grad_norm_(
                                self.agent.parameters(), self.grad_clip)
                            self.scaler.step(self.opt)
                            self.scaler.update()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(
                                self.agent.parameters(), self.grad_clip)
                            self.opt.step()

                        # .item() synchronizes the CUDA stream, so take the
                        # wall-clock measurement after it to report real step time.
                        loss_value = float(loss.detach().item())
                        step_seconds = time.perf_counter() - step_started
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
                            f"loss={loss_value:.6f}; prep={prep_seconds:.3f}s "
                            f"total={step_seconds:.3f}s ({steps_per_sec:.2f} steps/s)"
                            f"{memory}")
                        if self.save_every_steps and self.global_step % self.save_every_steps == 0:
                            self.save()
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
                if val_paths:
                    self._validate(val_paths)
                if epoch % self.save_every == 0:
                    self.save()
                if max_epochs is not None and epoch >= max_epochs:
                    break

            if self.global_step > 0 and (epoch or stop_event.is_set()):
                # Save even when the user interrupts halfway through an epoch.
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
        temporary = self.checkpoint + ".tmp"
        payload = {
            "format_version": 2,
            "model_state": self.agent.state_dict(),
            "optimizer_state": self.opt.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "global_step": self.global_step,
        }
        save_checkpoint(payload, self.checkpoint)
        self._log(
            f"CHECKPOINT SAVED path={self.checkpoint}; step={self.global_step}; "
            f"seconds={time.perf_counter() - started:.2f}")
