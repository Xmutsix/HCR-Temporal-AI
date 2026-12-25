# HCR-Temporal AI — visual game-agent research project

HCR-Temporal AI is an experimental agent that learns to play **Hill Climb Racing 2**
on a real Android phone by observing human demonstrations. The project is designed
as a research platform, not a finished or guaranteed winning bot.

## Current v2 model branch

The `temporal-transformer-v2` branch replaces the initial diffusion policy with a
deterministic multi-step action policy and upgrades the visual-temporal network:

- multi-scale foveated visual encoder;
- 512-dimensional visual features;
- 6-layer, 8-head temporal Transformer;
- 32-frame short-term visual memory;
- direct prediction of the next 12 gas/brake labels;
- balanced binary action loss;
- future action labels are aligned to frames *after* the input window;
- separate checkpoint: `checkpoints/agent_temporal_v2.pt`.

The model is approximately 20 million parameters. Exact parameter count and
runtime performance must be confirmed by running the included tests and profiling
on the target RTX 3060. Old `agent_bc.pt` checkpoints are intentionally not
loaded by v2 because their architecture and action objective are incompatible.

## How control works

| Action | PC key | Android keycode |
|---|---|---|
| Gas | Right Arrow / D | DPAD_RIGHT (22) |
| Brake | Left Arrow / A | DPAD_LEFT (21) |

Real key holds are sent through the scrcpy control socket. The app starts the
control server automatically. Do not open a second scrcpy window while the app
owns the control server.

## Modes

| Key | Mode | Function |
|---|---|---|
| F5 | RECORD | Forward human input and save synchronized frame/action demos |
| F6 | TRAIN | Train the model on recorded demonstrations |
| F9 | PLAY | Run autonomous control |
| F8 | RESET | Clear short-term memory/current recording |
| F10 | STOP | Stop the application |

## Important data requirement

A temporal model needs consecutive observations at a useful and stable frame rate.
The current ADB screenshot path (`adb exec-out screencap -p`) is slow and can
produce only a few observations per second. The separate control pump keeps manual
keys responsive, but it does **not** solve slow visual capture or autonomous
reaction latency. A persistent scrcpy video stream is the next high-priority
engineering task before judging gameplay quality.

For meaningful training, record varied complete runs: acceleration, braking,
airborne rotation, landing recovery, steep slopes, low-speed situations and
failures. A few dozen or a few hundred frames are only smoke-test data. Use
episode-level validation and compare against a fixed human baseline.

## Setup (Windows, global Python)

Use Python 3.10 or 3.11. If the global environment already has working PyTorch,
CUDA and OpenCV, do not reinstall them. Run `CHECK_ENV.bat`, then `run.bat`.
Install only a missing dependency. Do not blindly reinstall the CUDA stack from
`requirements.txt`.

## Training

1. Open HCR2 on the phone and launch `run.bat`.
2. Press F5, play a complete varied run, then press F5 again to save.
3. Repeat for multiple runs.
4. Press F6 to train. Press F6 again to stop and save.
5. Press F9 to test autonomous play.

Do not evaluate model quality from training loss alone. Check whether it changes
gas/brake at appropriate moments, then measure distance, survival time, flips,
recovery rate and completion rate over repeated comparable runs.

## Current limitations

- The v2 architecture and future-action training objective are implemented on a
  development branch; they have not yet been executed on the user's Windows/phone.
- ADB screenshot capture remains the major visual-latency bottleneck.
- The model has no reinforcement-learning phase yet. Behavioral cloning is the
  initial learning stage.
- Good gameplay cannot be claimed until adequate data, real-time capture,
  held-out evaluation and repeatable phone tests are completed.
