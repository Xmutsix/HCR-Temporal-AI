# HCR-Temporal AI — v0.1 scaffold

Research prototype for a visual Android game agent that learns to play
**Hill Climb Racing 2** by observing a human play, on a real phone over ADB.

## How control works
HCR2's two pedals (gas / brake) also respond to a keyboard, and the keyboard is
preferred over touch because **both pedals can be held at once** (gas+brake for
stops and air tricks). The policy already outputs two independent signals, so
each maps to one key held down or released:

| Action | Default key (PC) | Android keycode |
|--------|-----------------|-----------------|
| Gas    | ArrowRight / D  | `KEYCODE_DPAD_RIGHT` (22) |
| Brake  | ArrowLeft / A   | `KEYCODE_DPAD_LEFT` (21) |

Real key *hold* needs key-down/key-up events, so input goes over the **scrcpy
control socket** (low latency, proper holds). ADB `input keyevent` is kept only
as a debug fallback (it can only tap, not hold). All keys are configurable in
`config/default.yaml` under `control:`.

## Modes and hotkeys (v3)

The v3 workflow no longer exposes the old RECORD -> TRAIN behavioral-cloning
sequence. Each key is a toggle; keys are configurable in `config/default.yaml`.

| Key | Mode | What it does |
|---|---|---|
| F7 | AUTO | Recognizes game screens, starts races, drives with the current agent, records results and repeats. Requires OCR calibration and `automation.enabled: true`. |
| F9 | PLAY | Manually starts one autonomous gameplay session without automatic garage/results navigation. |
| F8 | reset | Resets the agent's temporal memory. |
| F10 | stop | Quits the process. |

The old demo recorder and behavioral-cloning code remains in the repository
temporarily for checkpoint/data compatibility, but is not part of the v3
hotkey workflow.

## Keyboard injection (scrcpy)
Control is sent from the PC keyboard, so the game on the phone receives your key
presses. This needs a **scrcpy control socket**. The normal scrcpy *app* (the window)
does NOT open the TCP port we use — but HCR **auto-starts** the scrcpy *control
server* for you (default `control.launch_scrcpy: true`). You do **not** need to run
the scrcpy app, and you shouldn't: two servers can't share the abstract socket.
Watch the game on the **phone**, not on the PC.

Manual alternative (only if auto-launch fails), from a PC terminal with
platform-tools + scrcpy installed:

```
adb push <scrcpy>/scrcpy-server /data/local/tmp/scrcpy-server.jar
adb forward tcp:27183 localabstract:scrcpy
adb shell CLASSPATH=/data/local/tmp/scrcpy-server.jar app_process / \
  com.genymobile.scrcpy.Server 2.4 tunnel_forward=true video=false audio=false \
  control=true cleanup=false max_size=0
# leave this running, then launch run.bat
```

The launcher auto-detects your scrcpy version via `scrcpy --version` and finds the
`scrcpy-server` binary (next to `scrcpy` on PATH, or via `control.scrcpy_server`).
The socket is at `127.0.0.1:27183` by default.

If the socket is not reachable, the launcher **does not crash**: it falls back to
`adb shell input keyevent`. That works for wiring/testing but a tap cannot *hold*
a pedal, so sustained gas/brake won't register as a hold — use scrcpy for real
play. You can also force a backend: `python main.py --backend adb`.

### Verifying control / troubleshooting
- **Live control works even before recording.** Just run `run.bat` (IDLE mode):
  your PC key presses are forwarded to the phone immediately. Press **F5** to also
  record them as demos. Gas = Right Arrow **or** D, Brake = Left Arrow **or** A.
  The log prints `[control] live: gas=1 brake=0 -> sent to phone` on every change.
- **Quick injection test** (no recording, no training):
  ```
  python main.py --test-control
  ```
  It holds GAS ~1s, BRAKE ~1s, both ~1s, then releases. If the car on the phone
  reacts, key injection works.
- **The car doesn't react?** The phone receives Android keycode
  `control.gas_keycode` (default 22 = DPAD_RIGHT) / `control.brake_keycode`
  (default 21 = DPAD_LEFT). If your game ignores those, try 32 (KEYCODE_D) / 29
  (KEYCODE_A) in `config/default.yaml`. Whichever PC key you press, the SAME
  Android keycode is sent.
- Make sure the game is open and on-screen, the phone is unlocked, and **no scrcpy
  window is running** (HCR starts its own control server).

## Learning by observation (v2 development branch)

The `temporal-transformer-v2` branch introduces a roughly 20M-parameter visual-temporal agent: 512-dimensional visual features, a 6-layer / 8-head Transformer with 32-frame memory, and a deterministic head that predicts the next 12 gas/brake actions. Training targets are aligned to future frames rather than repeating the last observed action. Its checkpoint is `checkpoints/agent_temporal_v2.pt`; older checkpoints are incompatible.

This architecture is experimental and has not yet been validated on the user's Windows/Android setup. See the continuous capture section below for the dedicated scrcpy video-stream implementation on the `realtime-scrcpy-stream` branch.

## Continuous video capture (realtime-scrcpy-stream branch)

The `realtime-scrcpy-stream` development branch adds a persistent H.264 stream
from scrcpy instead of calling `adb exec-out screencap -p` for every observation.
The existing control-only scrcpy session remains on TCP 27183; video uses a
separate SCID/session on TCP 27184. The stream is decoded continuously with PyAV.

- RECORD drains decoded video frames and labels each frame using the most recent
  keyboard state timestamped at or before that frame's receive timestamp.
- RECORD does not run neural inference on every frame, so GPU inference cannot
  throttle human demonstration capture.
- PLAY consumes the newest available frame and discards stale queued frames to
  minimize decision latency.
- Defaults are 1280 max capture dimension and up to 30 FPS. Actual FPS and dropped
  frames are logged; 30 FPS is a target, not a guarantee.
- This is not zero-latency: encoding, USB transfer, decoding, preprocessing and
  model inference all contribute delay. Measure end-to-end latency on the phone.
- PyAV is required: if absent, install only it with `python -m pip install av`.
  `CHECK_ENV.bat` checks this dependency.

Do not start a second scrcpy window. HCR starts its own isolated video and control
server sessions. If the video session fails, the app reports the error rather
than silently pretending screenshot capture is realtime.

## Learning by observation (no rewards)
We learn by **behavioral cloning**: train the policy to reproduce the human's key
presses from a short history of frames. No reward signal, no game-state
recognition — any understanding of the car's physics is expected to emerge from
enough varied demos.

```
# 1) Open HCR2 on the phone, then run the launcher (starts listening for hotkeys):
run.bat
#    F5  -> record a run, F5 again -> stop & save
#    (repeat as many times as you like)

# 2) Train on the recorded demos (also available standalone):
#    F6 in the running app, or:
python train_bc.py --config config/default.yaml --epochs 10

# 3) Let the agent drive: F9 in the running app. Stop with F9 / F10.
```

## Important limitations
This is an experimental architecture, not a trained HCR2 player. The visual
encoder, temporal Transformer and action head are randomly initialized until
trained. Keep `dry_run: true` (or pass `--dry-run`) until you have trained weights
and a real device connected. Real-device capture on this branch requires PyAV.

## Setup (Windows, global Python)
Use Python 3.10 or 3.11. The launcher uses the `python` executable found first in
PATH. A virtual environment is optional; if you already have working global
PyTorch/CUDA/OpenCV packages, do not reinstall them just to run this project.

1. Install Android Platform Tools and enable USB debugging.
2. Run `CHECK_ENV.bat` to verify Python, imports, CUDA, ADB and the phone.
3. Run `START_HCR.bat` to start the application.

Only install a missing dependency. The required packages are listed in
`requirements.txt`; install PyTorch separately from the official selector.
For the video stream, install only PyAV if CHECK_ENV reports it missing:
`python -m pip install av`.
https://pytorch.org/get-started/locally/
Choose a CUDA wheel compatible with your NVIDIA driver. Do not blindly run
`pip install -r requirements.txt` over an already working CUDA installation.

Check CUDA:
`python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"`
`nvidia-smi`

Check Android:
`adb devices`

Run a dry-run loop (no device needed if a fake adb is on PATH):
`python main.py --config config/default.yaml --dry-run --seconds 10`

## Defaults
Input 640x360 (letterboxed to keep the phone's aspect ratio); peripheral 160x90;
medium 320x180; foveal crop 192x192; feature dimension 512; Transformer 6 layers / 8 heads / 32 states; action horizon 12. These are v2 experimental defaults, not performance guarantees.

Online updates are intentionally disabled by default.

## Next milestones
1. Persistent low-latency video capture (scrcpy H.264) instead of per-frame ADB.
2. Collect many varied demos and train vision/gaze/action heads via BC.
3. Give the world-model head an action-conditioned objective so it can predict
   consequences (currently untrained).
4. Validate episode boundaries and add gated online adaptation.
5. Profile end-to-end latency and memory before scaling.


### scrcpy 4.1 protocol note
For scrcpy 4.x, this project enables send_stream_meta=true so the server
sends the 4-byte codec id followed by the initial 12-byte SESSION packet with
the actual video dimensions. The 12-byte SESSION packet is distinct from the
12-byte media-frame header. The
configured video bitrate is 10 Mbps by default.


## EmbeddingGemma 2 (local image embeddings)

The Visual Detector Editor's `embedding` mode uses Google's real EmbeddingGemma 2 image encoder. The project loads the text+vision configuration and disables the unused audio encoder. Model weights are not committed to Git.

1. Run `INSTALL_EMBEDDINGGEMMA.bat` to install optional Sentence Transformers image support. The installer does not explicitly reinstall PyTorch.
2. Run `DOWNLOAD_EMBEDDINGGEMMA.bat`. It downloads/resumes the Hugging Face model into `models/embeddinggemma-2` (about 1.5 GB).
3. Run `RUN_VISION_EDITOR.bat`, select a region, choose `embedding`, and save its reference.
4. Test the same region. The model loads lazily on the first embedding operation, uses BF16 when CUDA supports it and FP32 otherwise; FP16 is deliberately not used. Once downloaded, inference is local/offline.

The editor stores a normalized 768-dimensional reference vector per ROI in `config/vision_regions.json`. These are semantic similarity scores, not calibrated probabilities. Image Matching remains a useful fast detector for stable buttons. EmbeddingGemma 2 is not yet a real-time runtime gate for automatic taps; that integration is separate.

Official model: https://huggingface.co/google/embeddinggemma-2. Google documents Sentence Transformers 6.1.0+, image input via `model.encode({"image": image})`, audio encoder disabling via `config_kwargs={"audio_config": None}`, and BF16/FP32 precision (not FP16).

## Visual Detector Editor

Launch the separate desktop calibration window with `python main.py --vision-editor --no-dry-run`. It previews the connected phone, lets you draw normalized ROIs, save image/embedding references, and test OCR inside selected crops. See `VISUAL_DETECTOR_EDITOR.md`. The editor is read-only and never taps the phone.

## Automatic sessions and evolutionary v3

The `evolutionary-agent-v3` branch adds F7 automatic game-session orchestration.
It uses OCR to recognize the garage, gameplay, crash/fuel terminal states and
the results panel. Start and Repeat taps are state-gated; the crash overlay and
revive prompt are never tapped. The agent waits one second after gameplay is
confirmed. Episode distance, coins and terminal reason are written to
`evolution/episodes.jsonl`.

See [AUTO_MODE.md](AUTO_MODE.md) for Tesseract installation, coordinate
calibration and safety instructions. Auto mode is disabled by default until
OCR and tap positions are checked on the actual phone.

The branch also adds `hcr_ai/evolution.py`, a reproducible elitist evolution
strategy for a compact controller genome, plus unit tests for the session
state machine and selection. This engine is not yet connected to the legacy
Transformer's weights. The next stage is the full-frame CNN + GRU policy and
its integration with the evolution loop. No on-device validation has been
performed yet.
