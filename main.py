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
import time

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
    parser.add_argument("--mode", choices=["play", "auto"], default=None,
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
    parser.add_argument("--inspect-screen", action="store_true",
                        help="OCR one live phone screenshot and print detected game state; no taps")
    parser.add_argument("--test-control", action="store_true",
                        help="send GAS/BRAKE to the phone for a few seconds to verify "
                             "key injection works, then exit (no recording/training)")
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

    if args.test_control:
        from hcr_ai.android import ADBBridge
        from hcr_ai.control import build_controller, KeyState
        adb = ADBBridge(cfg["runtime"].get("adb_serial"),
                        cfg["android"]["adb_timeout_sec"])
        ctrl = build_controller(cfg, adb, dry_run=False)
        print(f"[test-control] controller: {type(ctrl).__name__}")
        print("[test-control] holding GAS 1s, BRAKE 1s, BOTH 1s, then releasing...")
        for label, state in [("GAS", KeyState(gas=True)),
                             ("BRAKE", KeyState(brake=True)),
                             ("BOTH", KeyState(gas=True, brake=True)),
                             ("release", KeyState())]:
            print(f"[test-control] -> {label}")
            ctrl.apply(state)
            time.sleep(1.0)
        ctrl.close()
        print("[test-control] done. If the car reacted on the phone, injection works;\n"
              "             if not, the game may need different keycodes "
              "(control.gas_keycode/brake_keycode).")
        return

    if args.inspect_screen:
        from hcr_ai.android import ADBBridge
        from hcr_ai.session import GameScreenRecognizer
        adb = ADBBridge(cfg["runtime"].get("adb_serial"),
                        cfg["android"]["adb_timeout_sec"])
        adb.check()
        observation = GameScreenRecognizer(cfg.get("automation", {})).classify(adb.screenshot())
        print("[screen] state:", observation.screen.value)
        print("[screen] distance_m:", observation.distance_m)
        print("[screen] coins:", observation.coins)
        print("[screen] OCR:", observation.text)
        return

    app = App(cfg, device, dry=dry, no_record=args.no_record)

    print("Hotkeys: F7 auto | F9 manual play | F8 reset | F10 stop "
          f"(dry_run={dry})")
    print("In IDLE (just running) your PC keys are forwarded LIVE to the phone.\n"
          "Press F5 to also record demos. Use --test-control to verify injection.")
    app.run(seconds=args.seconds, once=args.once, initial_mode=args.mode)


if __name__ == "__main__":
    main()
