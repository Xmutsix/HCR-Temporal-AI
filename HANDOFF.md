# HANDOFF — HCR-Temporal AI

## Current branches

- `main`: stable baseline.
- `stability-fixes`: draft PR #9 with controller retries, compressed-demo fixes,
  streaming trainer memory use, eval-mode handling and regression tests.
- `temporal-transformer-v2`: new model/training rewrite based on
  `stability-fixes`. This is a development branch; do not merge until tests and
  Windows/Android runtime checks pass.

## User hardware / runtime

- Windows 11, global Python 3.10.6.
- PyTorch 2.11.0+cu128, CUDA available.
- NVIDIA RTX 3060 12 GB, 32 GB RAM.
- Android phone connected through ADB.
- User prefers global Python; do not introduce a mandatory venv or reinstall the
  working CUDA/PyTorch stack.

## v2 model changes

- Visual feature dimension: 512.
- Temporal Transformer: 6 layers, 8 attention heads, 32-frame context.
- Direct deterministic action head predicts 12 future gas/brake pairs.
- Replaced diffusion denoising with BCE-with-logits supervised objective.
- Trainer now aligns input frames to *future* action labels rather than repeating
  the action from the last input frame across the entire horizon.
- Pedal positive weights are estimated from recorded demos and clamped.
- New checkpoint path: `checkpoints/agent_temporal_v2.pt`; old checkpoints are
  incompatible and deliberately left untouched.
- Target model size is approximately 20M parameters. Verify exact count locally.

## Critical limitation

`ADBBridge.screenshot()` still calls `adb exec-out screencap -p` for every frame.
This is slow (historically 100–500 ms). The separate 50 Hz control pump keeps
manual input independent of capture, but PLAY decisions are still limited by
capture latency. Implement a persistent scrcpy video stream and timestamped
frame/action synchronization before claiming real-time gameplay.

## Required validation before merging

1. Run `python -m pytest -q` in the user's global Windows Python environment.
2. Confirm model parameter count is in the intended ~20M range.
3. Confirm VRAM use and inference latency on RTX 3060 12 GB.
4. Record several complete runs at a stable frame rate.
5. Verify the trainer uses future labels and skips demos shorter than
   `sequence_length + horizon`.
6. Compare autonomous gameplay over repeated fixed-seed / comparable runs.
7. Do not claim that the model plays well until real device tests support it.

## User-facing workflow

Use Russian. Be direct and precise. User expects working archives/updates, not
just conceptual plans. Do not ask them to reinstall their working Python/CUDA
environment. The next implementation priority is persistent scrcpy video capture,
then proper episode-level evaluation and a controlled online/RL phase.
