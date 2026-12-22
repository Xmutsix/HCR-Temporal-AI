# HCR-Temporal AI — v0.1 scaffold

Research prototype for a visual Android game agent.

## Included
- ADB screenshot capture and basic touch bridge.
- Three-scale foveated encoder and learned gaze proposal.
- Short-window temporal Transformer.
- Latent reasoning block and world-model prediction head.
- Small conditional diffusion-style action-sequence sampler.
- Bounded replay buffer.

## Important limitations
This is an architectural scaffold, not a trained Hill Climb Racing 2 player.
The gaze controller and policy are randomly initialized until trained.
The ADB swipe controller is a slow MVP bridge, not low-latency continuous touch.
For real-time control, replace it with a persistent scrcpy control channel or
an Android companion/controller. Keep dry_run enabled until the policy is trained.

## Setup
Use Python 3.10 or 3.11. Install Android platform-tools and enable USB debugging.
Create a virtual environment, then install PyTorch using the official selector:
https://pytorch.org/get-started/locally/
Choose a CUDA wheel compatible with your NVIDIA driver. Then run:
`pip install -r requirements.txt`

Check CUDA:
`python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"`
`nvidia-smi`

Check Android:
`adb devices`

Run one frame:
`python main.py --config config/default.yaml --once`

Run a dry-run loop:
`python main.py --config config/default.yaml --dry-run --seconds 10`

## Defaults
Input 640x360; peripheral 160x90; medium 320x180; foveal crop 192x192;
feature dimension 256; Transformer 4 layers / 8 heads / 16 states;
action horizon 12; 4 denoising steps.

These are initial research settings, not performance guarantees. Lower dimensions
if VRAM is limited. The current policy is untrained and its actions are not useful
until trained. Online updates are intentionally disabled by default.

## Next milestones
1. Replace repeated ADB screenshots with persistent low-latency video.
2. Replace swipe control with reliable press/release touch control.
3. Collect demonstrations and train vision/gaze/action heads.
4. Validate rewards and episode boundaries.
5. Train a baseline policy, then add gated online adaptation.
6. Profile end-to-end latency and memory before scaling.
