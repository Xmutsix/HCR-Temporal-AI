"""Mode-transition rules and future-action clip construction."""
import numpy as np
import torch

from hcr_ai.runtime import Mode, plan_transition, App
from hcr_ai.training import build_clips, BehavioralCloningTrainer
from hcr_ai.dataset import DemoRecorder


def test_plan_transition_keeps_recorder_only_in_active_modes():
    assert plan_transition(Mode.IDLE, Mode.RECORD, True)["new_recorder"] is True
    assert plan_transition(Mode.IDLE, Mode.IDLE, True)["new_recorder"] is False
    assert plan_transition(Mode.RECORD, Mode.IDLE, True)["save_recorder"] is True
    assert plan_transition(Mode.PLAY, Mode.IDLE, True)["save_recorder"] is True
    assert plan_transition(Mode.IDLE, Mode.TRAIN, True)["save_recorder"] is False
    assert plan_transition(Mode.IDLE, Mode.PLAY, True)["reset_agent"] is True
    assert plan_transition(Mode.IDLE, Mode.RECORD, True)["reset_agent"] is False
    assert plan_transition(Mode.IDLE, Mode.TRAIN, True)["start_training"] is True
    assert plan_transition(Mode.TRAIN, Mode.IDLE, True)["stop_training"] is True
    assert plan_transition(Mode.IDLE, Mode.PLAY, False)["new_recorder"] is False
    assert plan_transition(Mode.IDLE, Mode.PLAY, True)["new_recorder"] is True


def test_build_clips_targets_future_keystates(tmp_path):
    seq, horizon = 8, 4
    rec = DemoRecorder(64, 36)
    rng = np.random.default_rng(0)
    n = 20
    keys = []
    for _ in range(n):
        fr = (rng.random((36, 64, 3)) * 255).astype(np.uint8)
        k = (int(rng.random() > .5), int(rng.random() > .5))
        keys.append(k)
        rec.add(fr, k)
    rec.save(tmp_path / "demo.pt")

    clips = build_clips(tmp_path, seq, horizon)
    assert len(clips) == n - seq - horizon + 1
    clip_frames, clip_plan = clips[0]
    assert clip_frames.shape == (seq, 3, 36, 64)
    assert clip_plan.shape == (horizon, 2)
    expected = torch.tensor(keys[seq:seq + horizon], dtype=torch.float)
    assert torch.allclose(clip_plan, expected)


def test_app_toggle_flips_each_mode_to_idle():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "config" / "default.yaml"))
    app = App(cfg, torch.device("cpu"), dry=True, no_record=True)
    app.toggle("record")
    assert app.mode == Mode.RECORD
    app.toggle("record")
    assert app.mode == Mode.IDLE
    app.toggle("play")
    assert app.mode == Mode.PLAY
    app.toggle("record")
    assert app.mode == Mode.RECORD
    app.toggle("record")
    assert app.mode == Mode.IDLE


def test_control_pump_applies_keys_without_capture():
    import threading
    import time
    import yaml
    from pathlib import Path
    from hcr_ai.control import KeyState

    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "config" / "default.yaml"))
    app = App(cfg, torch.device("cpu"), dry=True, no_record=True)

    class FakeListener:
        gas = False
        brake = False

    class RecordingController:
        gas_kc = 22
        brake_kc = 21

        def __init__(self):
            self.states = []
            self._prev = KeyState()

        def apply(self, state):
            changed = state != self._prev
            self._prev = KeyState(state.gas, state.brake)
            if changed:
                self.states.append((state.gas, state.brake))
            return changed

    app.listener = FakeListener()
    app.controller = RecordingController()
    app.mode = Mode.RECORD
    thread = threading.Thread(target=app._control_pump, daemon=True)
    thread.start()
    try:
        app.listener.gas = True
        time.sleep(0.15)
        assert (True, False) in app.controller.states
        app.listener.gas = False
        time.sleep(0.15)
        assert app.controller.states[-1] == (False, False)
    finally:
        app.stop_event.set()
        thread.join(timeout=2)


def test_training_checkpoint_resumes_model_optimizer_and_step(tmp_path):
    import torch.nn as nn

    checkpoint = tmp_path / "resume.pt"
    cfg = {
        "learning": {
            "checkpoint": str(checkpoint),
            "log_file": str(tmp_path / "training.log"),
            "batch_size": 1,
            "lr": 1e-3,
        },
        "dataset": {"dir": str(tmp_path)},
        "temporal": {"sequence_length": 4},
        "policy": {"horizon": 2},
    }
    torch.manual_seed(7)
    first = nn.Linear(1, 1)
    trainer = BehavioralCloningTrainer(first, cfg, torch.device("cpu"))
    first(torch.ones(1, 1)).sum().backward()
    trainer.opt.step()
    trainer.global_step = 9
    expected = first.weight.detach().clone()
    trainer.save()
    trainer.logger.close()

    resumed = nn.Linear(1, 1)
    trainer2 = BehavioralCloningTrainer(resumed, cfg, torch.device("cpu"))
    try:
        assert trainer2.global_step == 9
        assert torch.equal(resumed.weight.detach(), expected)
        assert trainer2.opt.state_dict()["state"]
    finally:
        trainer2.logger.close()
