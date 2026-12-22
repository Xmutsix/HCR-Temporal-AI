"""Mode-transition rules and demo->clip building (no phone / GPU needed)."""
import numpy as np
import torch

from hcr_ai.runtime import Mode, plan_transition, App
from hcr_ai.training import build_clips
from hcr_ai.dataset import DemoRecorder


def test_plan_transition_keeps_recorder_only_in_active_modes():
    # entering RECORD creates a recorder; IDLE does not
    assert plan_transition(Mode.IDLE, Mode.RECORD, True)["new_recorder"] is True
    assert plan_transition(Mode.IDLE, Mode.IDLE, True)["new_recorder"] is False
    # leaving RECORD/PLAY saves the recorder
    assert plan_transition(Mode.RECORD, Mode.IDLE, True)["save_recorder"] is True
    assert plan_transition(Mode.PLAY, Mode.IDLE, True)["save_recorder"] is True
    assert plan_transition(Mode.IDLE, Mode.TRAIN, True)["save_recorder"] is False
    # only PLAY resets the agent's memory
    assert plan_transition(Mode.IDLE, Mode.PLAY, True)["reset_agent"] is True
    assert plan_transition(Mode.IDLE, Mode.RECORD, True)["reset_agent"] is False
    # training starts/stops only on TRAIN edges
    assert plan_transition(Mode.IDLE, Mode.TRAIN, True)["start_training"] is True
    assert plan_transition(Mode.TRAIN, Mode.IDLE, True)["stop_training"] is True
    # record_in_active gates the recorder during autonomous play
    assert plan_transition(Mode.IDLE, Mode.PLAY, False)["new_recorder"] is False
    assert plan_transition(Mode.IDLE, Mode.PLAY, True)["new_recorder"] is True


def test_build_clips_targets_last_keystate(tmp_path):
    seq, horizon = 16, 12
    rec = DemoRecorder(640, 360)
    rng = np.random.default_rng(0)
    n = 20
    keys = []
    for _ in range(n):
        fr = (rng.random((360, 640, 3)) * 255).astype(np.uint8)
        k = (int(rng.random() > .5), int(rng.random() > .5))
        keys.append(k)
        rec.add(fr, k)
    rec.save(tmp_path / "demo.pt")

    clips = build_clips(tmp_path, seq, horizon)
    assert len(clips) == n - seq + 1
    clip_frames, clip_plan = clips[0]
    assert clip_frames.shape == (seq, 3, 360, 640)
    assert clip_plan.shape == (horizon, 2)
    # each plan row equals the keystate at the window's last frame, repeated
    expected = torch.tensor(keys[seq - 1], dtype=torch.float)
    assert torch.allclose(clip_plan, expected.unsqueeze(0).expand(horizon, -1))


def test_app_toggle_flips_each_mode_to_idle():
    # Regression: a mode hotkey must both enter and leave its mode, and modes are
    # mutually exclusive (entering one leaves the other).
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "config" / "default.yaml"))
    app = App(cfg, torch.device("cpu"), dry=True, no_record=True)
    app.toggle("record")
    assert app.mode == Mode.RECORD
    app.toggle("record")  # second press must leave the mode
    assert app.mode == Mode.IDLE

    app.toggle("play")
    assert app.mode == Mode.PLAY
    app.toggle("record")  # switches from play to record, not both
    assert app.mode == Mode.RECORD
    app.toggle("record")
    assert app.mode == Mode.IDLE
