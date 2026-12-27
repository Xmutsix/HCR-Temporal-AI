"""Runtime state machine for the HCR agent.

Modes (toggled by hotkeys):
  IDLE   - resting, listening for hotkeys only
  RECORD - the PC is the phone's keyboard: your key presses are forwarded to the
           phone AND recorded as (frame, keystate) demos
  TRAIN  - behavioral-cloning training runs on the collected demos (on GPU);
           toggling off saves the weights
  PLAY   - the agent drives the phone autonomously (optionally keeps recording)

All control comes from the PC keyboard (see control.py / listener.py), so the
game receives your key presses. Training and play use the same agent object, so
weights updated during TRAIN are immediately available to PLAY.
"""
from __future__ import annotations

import threading
import time
import datetime
import json
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import torch

from .android import ADBBridge
from .agent import HCRTemporalAgent
from .control import build_controller, KeyState, actions_to_keystate
from .dataset import DemoRecorder
from . import listener as listener_mod
from .training import BehavioralCloningTrainer
from .checkpoint import load_checkpoint
from .video import ScrcpyVideoStream
from .session import GameSessionManager


class Mode(Enum):
    IDLE = "idle"
    RECORD = "record"
    TRAIN = "train"
    PLAY = "play"
    AUTO = "auto"


def plan_transition(current, target, record_in_active):
    """Pure description of the side effects of moving current -> target.

    Kept side-effect free so it can be unit-tested without a phone or a GPU.
    """
    return {
        "save_recorder": current in (Mode.RECORD, Mode.PLAY),
        "new_recorder": target in (Mode.RECORD, Mode.PLAY)
        and (target == Mode.RECORD or record_in_active),
        "reset_agent": target in (Mode.PLAY, Mode.AUTO),
        "start_training": target == Mode.TRAIN and current != Mode.TRAIN,
        "stop_training": current == Mode.TRAIN and target != Mode.TRAIN,
    }


def preprocess(frame, width, height, mode, device):
    if mode == "stretch":
        r = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    elif mode == "letterbox":
        h, w = frame.shape[:2]
        scale = min(width / w, height / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        r = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        top = (height - nh) // 2
        left = (width - nw) // 2
        r = cv2.copyMakeBorder(r, top, height - nh - top, left, width - nw - left,
                               cv2.BORDER_CONSTANT)
    elif mode == "crop":
        h, w = frame.shape[:2]
        scale = max(width / w, height / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        r = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        r = r[(nh - height) // 2:(nh - height) // 2 + height,
              (nw - width) // 2:(nw - width) // 2 + width]
    else:
        raise ValueError(f"unknown resize mode: {mode}")
    r = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
    arr = np.ascontiguousarray(r.transpose(2, 0, 1))
    return torch.from_numpy(arr).float().div_(255).unsqueeze(0).to(device)


def tensor_to_rgb_uint8(x):
    a = x[0].cpu().numpy()  # (3,H,W) float [0,1]
    return (np.clip(a, 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)


class App:
    def __init__(self, cfg, device, dry=False, no_record=False):
        self.cfg, self.device, self.dry = cfg, device, dry
        self.no_record = no_record
        rt, ctl = cfg["runtime"], cfg["control"]
        self.w, self.h = rt["image_width"], rt["image_height"]
        self.resize_mode = rt.get("image_resize", "letterbox")
        self.threshold = ctl.get("threshold", 0.5)
        self.record_in_active = ctl.get("record_in_active", True)
        self.dataset_dir = cfg["dataset"]["dir"]

        self.adb = ADBBridge(rt.get("adb_serial"), cfg["android"]["adb_timeout_sec"])
        if not dry:
            self.adb.check()
        self.agent = HCRTemporalAgent(cfg)
        self.checkpoint_loaded = False
        ckpt = cfg["learning"].get("checkpoint")
        if ckpt and (Path(ckpt).exists() or Path(str(ckpt) + ".tmp").exists() or Path(str(ckpt) + ".bak").exists()):
            payload, loaded_path, load_error = load_checkpoint(ckpt, map_location=device)
            if payload is not None:
                # New checkpoints also contain optimizer/resume metadata; runtime only
                # needs model weights. Raw legacy state_dict files remain supported.
                weights = payload["model_state"] if (
                    isinstance(payload, dict) and "model_state" in payload) else payload
                self.agent.load_state_dict(weights)
                self.checkpoint_loaded = True
                print(f"[init] loaded weights <- {loaded_path}")
            else:
                print("[checkpoint] WARNING: no valid checkpoint or backup was found.")
                print("[checkpoint] Starting with fresh model weights; training demos are untouched.")
                if load_error:
                    print(f"[checkpoint] Last load error: {load_error}")
        # BatchNorm/Dropout must be in inference mode during live play.
        # Trainer explicitly switches to train() and restores eval() on exit.
        self.agent.to(device).eval()
        parameter_count = self.agent.parameter_count()
        print(f"[model] HCR Temporal v2: {parameter_count / 1_000_000:.2f}M parameters")
        self.controller = build_controller(cfg, self.adb, dry)
        self.video_stream = None
        cap = cfg.get("capture", {})
        if not dry and cap.get("backend", "scrcpy") == "scrcpy":
            self.video_stream = ScrcpyVideoStream(
                self.adb, server_jar=ctl.get("scrcpy_server"),
                version=ctl.get("scrcpy_version"), port=cap.get("video_port", 27184),
                max_size=cap.get("max_size", 1280), max_fps=cap.get("max_fps", 30),
                bit_rate=cap.get("video_bit_rate", 8000000),
                queue_size=cap.get("queue_size", 180))
            try:
                self.video_stream.start()
            except Exception:
                self.video_stream.close()
                self.controller.close()
                raise

        self.mode = Mode.IDLE
        self.recorder = None
        self.lock = threading.Lock()
        self.recorder_lock = threading.Lock()
        self.train_stop = threading.Event()
        self.train_thread = None
        self.stop_event = threading.Event()
        self.listener = None
        self._last_ctrl_state = KeyState()
        # Control is applied by a dedicated ~50 Hz pump (see _control_pump),
        # decoupled from the slow screenshot/inference loop. _latest_policy_state
        # is written by step() in PLAY so the pump can forward the agent's plan.
        self._latest_policy_state = KeyState()
        self.session_manager = GameSessionManager(cfg.get("automation", {}))
        self._auto_terminal_reason = "unknown"
        self._control_thread = None

    # -- mode machine -------------------------------------------------------
    def _mode_for(self, name):
        return {"record": Mode.RECORD, "train": Mode.TRAIN,
                "play": Mode.PLAY, "auto": Mode.AUTO}[name]

    def toggle(self, name):
        target = Mode.IDLE if self.mode == self._mode_for(name) else self._mode_for(name)
        self._apply(target)

    def _apply(self, target):
        with self.lock:
            if target == Mode.AUTO and (self.dry or not self.cfg.get("automation", {}).get("enabled", False)):
                print("[auto] disabled: enable automation in config and launch with --no-dry-run after OCR calibration.")
                return
            if (target == Mode.AUTO and not self.checkpoint_loaded
                    and not self.cfg.get("automation", {}).get("allow_untrained_agent", False)):
                print("[auto] disabled: no valid model checkpoint was loaded. "
                      "Do not run an untrained legacy policy; complete the v3 policy/evolution stage first.")
                return
            if target == self.mode:
                return
            p = plan_transition(self.mode, target, self.record_in_active)
            if p["save_recorder"]:
                self._save_recorder()
            if p["stop_training"] and not self._stop_training():
                # Do not enter PLAY while a previous training thread may still
                # be updating the same model parameters.
                print("[train] stop is still pending; mode transition cancelled.")
                return
            if p["reset_agent"]:
                self.agent.reset()
                self._latest_policy_state = KeyState()
                if target == Mode.AUTO:
                    self.session_manager.resume()
                    self._auto_terminal_reason = "unknown"
            if p["new_recorder"] and not self.no_record:
                # Discard idle frames so a new demo never inherits stale images.
                if self.video_stream is not None:
                    self.video_stream.drain()
                # Compression belongs to the dataset config. Keeping frames as
                # JPEG avoids multi-gigabyte RAM spikes during long recordings.
                self.recorder = DemoRecorder(
                    self.w, self.h,
                    self.cfg["dataset"].get("compress_jpeg", True))
            else:
                self.recorder = None
            if p["start_training"]:
                self._start_training()
            self.mode = target
        print(f"[mode] -> {target.value}")

    def _start_training(self):
        self.train_stop.clear()
        trainer = BehavioralCloningTrainer(self.agent, self.cfg, self.device)
        self.train_thread = threading.Thread(target=trainer.run,
                                            args=(self.train_stop,), daemon=True)
        self.train_thread.start()

    def _stop_training(self):
        self.train_stop.set()
        if self.train_thread is not None:
            self.train_thread.join(timeout=60)
            if self.train_thread.is_alive():
                print("[train] WARNING: training did not stop within 60s; "
                      "keeping the thread reference and refusing mode transition.")
                return False
        self.train_thread = None
        return True

    def _save_recorder(self):
        with self.recorder_lock:
            recorder, self.recorder = self.recorder, None
            if recorder and len(recorder) > 0:
                Path(self.dataset_dir).mkdir(parents=True, exist_ok=True)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                kind = "human" if self.mode == Mode.RECORD else "agent"
                path = recorder.save(f"{self.dataset_dir}/{kind}_{stamp}.pt")
                print(f"[record] saved {len(recorder)} frames -> {path}")

    # -- input / listener ---------------------------------------------------
    def start_listener(self):
        if not (self.cfg["control"].get("listen", True) and not self.dry):
            return

        def on_hotkey(name):
            if name == "stop":
                self.stop_event.set()
                return
            if name == "reset":
                self.agent.reset()
                if self.recorder:
                    self.recorder.clear()
                print("[reset] memory / current recording cleared")
                return
            self.toggle(name)

        hotkeys = {k: self.cfg["control"]["hotkeys"][k]
                   for k in ("play", "auto", "reset", "stop")}
        self.listener = listener_mod.PcKeyListener(
            self.cfg["control"]["gas_key"], self.cfg["control"]["brake_key"],
            hotkeys, on_hotkey)
        self.listener.start()

    # -- capture loop -------------------------------------------------------
    def step(self):
        # RECORD is a capture/labeling task, not an inference task. Drain every
        # decoded frame and align it with the keyboard state at its receive time.
        if self.video_stream is not None and self.mode == Mode.RECORD:
            packets = self.video_stream.read_all(timeout=2.0)
            last_keys = (False, False)
            with self.recorder_lock:
                recorder = self.recorder
                if recorder is not None:
                    for item in packets:
                        resized = preprocess(
                            item.image_bgr, self.w, self.h, self.resize_mode,
                            torch.device("cpu"))
                        image = tensor_to_rgb_uint8(resized)
                        if self.listener and hasattr(self.listener, "state_at"):
                            last_keys = self.listener.state_at(item.received_ns)
                        elif self.listener:
                            last_keys = self.listener.state()
                        recorder.add(image, last_keys)
            return None, KeyState.from_tuple(last_keys)

        if self.video_stream is not None:
            packet = self.video_stream.read_latest(timeout=2.0)
            frame = packet.image_bgr
        else:
            frame = self.adb.screenshot()
        x = preprocess(frame, self.w, self.h, self.resize_mode, self.device)
        with torch.inference_mode():
            result = self.agent.act(x)
        if self.mode == Mode.PLAY:
            state = actions_to_keystate(result["actions"], self.threshold)
            self._latest_policy_state = state
        else:
            state = KeyState(self.listener.gas, self.listener.brake) if self.listener else KeyState()
        if self.recorder is not None:
            with self.recorder_lock:
                if self.recorder is not None:
                    self.recorder.add(tensor_to_rgb_uint8(x), state.tuple())
        return result, state


    def _auto_step(self):
        """One autonomous session-manager tick; UI clicks are state-gated."""
        if self.video_stream is not None:
            packet = self.video_stream.read_latest(timeout=2.0)
            frame = packet.image_bgr
        else:
            frame = self.adb.screenshot()

        command = self.session_manager.observe(frame)
        self._latest_policy_state = KeyState()
        if command.phase.value == "running" and command.reason == "race started; one-second warmup":
            self.agent.reset()
            self._auto_terminal_reason = "unknown"
        if command.reason in ("crashed", "out_of_fuel"):
            self._auto_terminal_reason = command.reason

        if command.action == "tap_start":
            x = float(self.cfg["automation"].get("start_x", 0.88))
            y = float(self.cfg["automation"].get("start_y", 0.88))
            self.adb.tap_normalized(x, y, frame.shape[1], frame.shape[0])
            print(f"[auto] tap START at ({x:.3f},{y:.3f})")
        elif command.action == "tap_repeat":
            x = float(self.cfg["automation"].get("repeat_x", 0.10))
            y = float(self.cfg["automation"].get("repeat_y", 0.88))
            self.adb.tap_normalized(x, y, frame.shape[1], frame.shape[0])
            print(f"[auto] tap REPEAT at ({x:.3f},{y:.3f})")
        elif command.action == "drive":
            x = preprocess(frame, self.w, self.h, self.resize_mode, self.device)
            with torch.inference_mode():
                result = self.agent.act(x)
            self._latest_policy_state = actions_to_keystate(result["actions"], self.threshold)
            scores = result["actions"][0]
            print(f"[auto] episode={self.session_manager._episode} "
                  f"gas={int(self._latest_policy_state.gas)} "
                  f"brake={int(self._latest_policy_state.brake)} "
                  f"p=({float(scores[0,0]):.3f},{float(scores[0,1]):.3f})")
        elif command.action == "episode_done":
            obs = command.observation
            record = {
                "episode": self.session_manager._episode,
                "distance_m": obs.distance_m if obs else None,
                "coins": obs.coins if obs else None,
                "terminal_reason": self._auto_terminal_reason,
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            Path("evolution").mkdir(parents=True, exist_ok=True)
            with open("evolution/episodes.jsonl", "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + chr(10))
            print(f"[auto] EPISODE DONE distance={record['distance_m']}m "
                  f"coins={record['coins']} reason={self._auto_terminal_reason}")
        elif command.action == "neutral":
            self._latest_policy_state = KeyState()

        if command.action not in ("wait", "drive"):
            print(f"[auto] phase={command.phase.value} action={command.action}: {command.reason}")

    def _control_pump(self):
        """Forward the PC keyboard (or, in PLAY, the agent's policy) to the phone
        at ~50 Hz, independent of the slow screenshot/inference loop.

        This is what keeps key presses responsive: in RECORD the human's key state
        is applied continuously, not once per captured frame, so taps aren't lost
        and releases aren't delayed."""
        while not self.stop_event.is_set():
            try:
                if self.mode in (Mode.IDLE, Mode.RECORD):
                    state = (KeyState(self.listener.gas, self.listener.brake)
                             if self.listener else KeyState())
                    changed = state != self._last_ctrl_state
                    sent = self.controller.apply(state)
                    if self.mode == Mode.IDLE and changed:
                        self._last_ctrl_state = state
                        if sent:
                            print(f"[control] live: gas={int(state.gas)} "
                                  f"brake={int(state.brake)} -> sent to phone "
                                  f"(keycodes {self.controller.gas_kc}/"
                                  f"{self.controller.brake_kc})")
                        else:
                            print(f"[control] live: gas={int(state.gas)} "
                                  f"brake={int(state.brake)} -> NOT delivered "
                                  f"(control reconnecting...)")
                elif self.mode in (Mode.PLAY, Mode.AUTO):
                    self.controller.apply(self._latest_policy_state)
            except OSError:
                pass
            time.sleep(0.02)

    def run(self, seconds=None, once=False, initial_mode=None):
        if initial_mode:
            self._apply(self._mode_for(initial_mode))
        self.start_listener()
        # Dedicated ~50 Hz control pump, decoupled from the slow capture loop.
        self._control_thread = threading.Thread(target=self._control_pump, daemon=True)
        self._control_thread.start()
        end = time.time() + seconds if seconds else None
        n = 0
        try:
            while not self.stop_event.is_set():
                if self.mode in (Mode.RECORD, Mode.PLAY, Mode.AUTO):
                    try:
                        if self.mode == Mode.AUTO:
                            self._auto_step()
                            n += 1
                            if once or (end and time.time() >= end):
                                break
                            continue
                        res, state = self.step()
                    except Exception as exc:  # keep the loop alive on a bad frame
                        print(f"[warn] frame error: {exc}")
                        time.sleep(0.2)
                        continue
                    if res is None:
                        if self.video_stream is not None and n % 30 == 0:
                            print(f"[record] fps={self.video_stream.current_fps:.1f} "
                                  f"decoded={self.video_stream.frames_decoded} "
                                  f"dropped={self.video_stream.frames_dropped} "
                                  f"queued={self.video_stream.frames.qsize()}")
                    else:
                        gaze = res["gaze"]["center"][0].cpu().numpy()
                        scale = float(res["gaze"]["scale"][0, 0].cpu())
                        scores = res["actions"][0]
                        first_gas = float(scores[0, 0].cpu())
                        first_brake = float(scores[0, 1].cpu())
                        mean_gas = float(scores[:, 0].mean().cpu())
                        mean_brake = float(scores[:, 1].mean().cpu())
                        print(f"{n:04d} [play] gas={int(state.gas)} "
                              f"brake={int(state.brake)} "
                              f"p0=({first_gas:.3f},{first_brake:.3f}) "
                              f"p12_mean=({mean_gas:.3f},{mean_brake:.3f}) "
                              f"gaze=({gaze[0]:.2f},{gaze[1]:.2f}) scale={scale:.2f}")
                    n += 1
                elif self.mode == Mode.IDLE:
                    # Live key forwarding is handled by _control_pump, so this
                    # branch just idles. (Kept for clarity / future idle work.)
                    time.sleep(0.02)
                else:  # TRAIN
                    time.sleep(0.05)
                if once or (end and time.time() >= end):
                    break
        finally:
            if self.mode in (Mode.RECORD, Mode.PLAY):
                self._save_recorder()
            if self.train_thread is not None:
                self._stop_training()
            self.stop_event.set()  # stop the control pump too
            if self._control_thread is not None:
                self._control_thread.join(timeout=5)
            if self.video_stream is not None:
                self.video_stream.close()
            self.controller.close()
            if self.listener is not None:
                self.listener.stop()
