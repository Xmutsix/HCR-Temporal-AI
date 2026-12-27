# Automatic HCR2 sessions (v3)

The `evolutionary-agent-v3` branch adds an F7 automatic-session mode.

## Current behavior

- Recognizes garage, gameplay, driver-crashed, out-of-fuel and result screens using OCR.
- Taps Start only after the garage classification is stable.
- Waits one second after gameplay is detected before allowing the policy to drive.
- Releases gas/brake on terminal or uncertain states.
- Waits for the results panel and records the recognized distance, coins and terminal reason to `evolution/episodes.jsonl`.
- Taps Repeat only after the result screen is confirmed.
- Never taps the crash overlay or revive button. If a transition times out, automation pauses for manual inspection.

## Setup

1. Install the Python OCR wrapper: `python -m pip install pytesseract`.
2. Install Tesseract OCR for Windows and the Russian + English language packs.
3. Set `automation.tesseract_cmd` in `config/default.yaml` to the actual `tesseract.exe` path.
4. Start the game in the garage, connect the phone, and verify ADB/scrcpy.
5. Test recognition without clicking: `python main.py --inspect-screen --no-dry-run`. Confirm that garage, gameplay and results are classified correctly and that distance/coins are read.
6. Keep `automation.enabled: false` until you have calibrated the tap coordinates and checked OCR output. After calibration, set it to `true`. A valid agent checkpoint is also required; `automation.allow_untrained_agent` defaults to `false` so the legacy randomly initialized policy cannot drive the phone.
7. Start with `START_HCR.bat`, then press F7. Use F10 to stop.

Default normalized button positions are based on the supplied 16:9 screenshots:
- Start: (0.88, 0.88)
- Repeat: (0.10, 0.88)

These are calibration defaults, not guaranteed coordinates. Check them against the actual device display before enabling taps. The first run should be supervised.

## Evolution foundation

`hcr_ai/evolution.py` contains a reproducible rank-based evolution strategy for a compact controller genome. It preserves elites and mutates children, and refuses to advance a generation until all candidates have completed an episode. It is not yet wired to the existing Transformer weights; the current F7 mode is an automation and episode-collection milestone. The next stage replaces the foveated imitation-learning agent with a compact full-frame CNN + GRU policy and connects its controller genome to this evolution engine. Until that is done, do not set `allow_untrained_agent: true` just to bypass the checkpoint guard.

## Known limitations

- OCR has not yet been calibrated against live frames from the target phone.
- Distance/coin OCR may return `null` when text is missed. Such an episode must be marked invalid for fitness selection rather than assigned a fabricated score.
- This branch has not been executed on the user's Windows/Android device. Do not treat the first automated runs as unattended until the state recognizer and tap positions have been verified.
- Keep the existing checkpoints and demo folders; this branch does not delete them.
