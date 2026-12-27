# Automatic sessions and evolutionary training

## Safety-first implementation

The v3 branch adds a visual session state machine. It recognizes the garage,
gameplay, crash/fuel terminal screens and the result screen. It only taps Start
or Repeat after the corresponding screen has been stably recognized. It never
blindly taps the "continue" overlay and never buys a revive. An unknown screen
causes a neutral action or a pause.

The recognizer uses Tesseract OCR. Install the Python wrapper:

```powershell
python -m pip install pytesseract
```

Install the Tesseract OCR Windows application separately and configure its
executable path in `config/default.yaml` under `automation.tesseract_cmd`.
The OCR language pack must include Russian and English (`rus+eng`). If the
screen cannot be recognized, auto mode must remain paused; do not lower
confidence thresholds just to force clicks.

## Session flow

`WAITING -> STARTING -> RUNNING -> WAIT_RESULTS -> RESULTS -> RESTARTING`

- Start is tapped only in the garage.
- The policy starts one second after gameplay is confirmed.
- Crash and out-of-fuel end the episode.
- Results are read from the summary screen.
- Repeat is tapped only after the results screen is confirmed.
- The manager never taps the revive/continue prompt.

## Evolution

`hcr_ai/evolution.py` provides a reproducible rank-based evolutionary strategy
for a compact controller genome. Distance dominates fitness; coins are a small
secondary objective. Crash is logged and receives only a capped penalty so a
long successful run is not discarded merely because it eventually crashed.
Every candidate must complete an episode before selection.

This is the evolution engine foundation, not yet a claim that the current
Transformer policy has been connected to the genome. The visual encoder and
temporal policy integration is the next implementation stage.

## Important calibration

The Start and Repeat tap locations are normalized coordinates and depend on
the device's aspect ratio and UI layout. Before enabling automatic taps, verify
them against the actual phone screenshot. The OCR classifier must also be
validated on real captures of every state. Keep automatic mode disabled until
those checks are complete.
