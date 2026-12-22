"""Entry point: launch the HCR agent and listen for hotkeys.

Workflow (all control from the PC keyboard):
  F5  toggle RECORD  - your key presses are sent to the phone and recorded as demos
  F6  toggle TRAIN   - behavioral-cloning training on the demos (GPU); off = save
  F9  toggle PLAY    - the agent drives the phone autonomously
  F8  reset          - forget the previous run / clear the current recording
  F10 stop           - quit the process

Run `run.bat` (or START_HCR.bat) on your PC. Use --dry-run to test without a
phone (no input is sent). See README.md.
"""
import argparse
import threading

import torch
import yaml

from hcr_ai.device import resolve_device
from hcr_ai.runtime import App, Mode


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--mode", choices=["record", "play"], default=None,
                        help="start directly in this mode (headless/testing)")
    parser.add_argument("--dry-run", action="store_true",
                        help="force dry-run (no input sent, no listener)")
    parser.add_argument("--no-dry-run", action="store_true",
                        help="override config dry_run (control the phone)")
    parser.add_argument("--no-record", action="store_true",
                        help="do not write demo files this session")
    parser.add_argument("--backend", choices=["scrcpy", "adb", "null"], default=None,
                        help="override control.backend from config")
    parser.add_argument("--seconds", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg["control"]["backend"] = args.backend
    device = resolve_device(cfg["runtime"]["device"])
    print("Device:", device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("GPU:", torch.cuda.get_device_name(0))

    dry = args.dry_run or (cfg["runtime"].get("dry_run", True) and not args.no_dry_run)
    app = App(cfg, device, dry=dry, no_record=args.no_record)

    print("Hotkeys: F5 record | F6 train | F9 play | F8 reset | F10 stop "
          f"(dry_run={dry})")
    app.run(seconds=args.seconds, once=args.once, initial_mode=args.mode)


if __name__ == "__main__":
    main()
