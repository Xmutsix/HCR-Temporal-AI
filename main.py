"""HCR-Temporal AI entry point."""
import argparse
import time
import torch
import yaml
from hcr_ai.device import resolve_device
from hcr_ai.runtime import App

def load_config(path):
    with open(path, encoding="utf-8") as f: return yaml.safe_load(f)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="config/default.yaml")
    parser.add_argument("--once",action="store_true")
    parser.add_argument("--mode",choices=["play","auto"],default=None)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--no-dry-run",action="store_true")
    parser.add_argument("--no-record",action="store_true")
    parser.add_argument("--backend",choices=["scrcpy","adb","null"],default=None)
    parser.add_argument("--seconds",type=float,default=None)
    parser.add_argument("--inspect-screen",action="store_true")
    parser.add_argument("--vision-editor",action="store_true",help="open standalone Visual Detector Editor")
    parser.add_argument("--test-control",action="store_true")
    args=parser.parse_args();cfg=load_config(args.config)
    if args.backend:cfg["control"]["backend"]=args.backend
    if args.vision_editor:
        from hcr_ai.vision_editor import launch_vision_editor
        launch_vision_editor({**cfg.get("automation",{}),"adb_serial":cfg["runtime"].get("adb_serial"),
                              "adb_timeout_sec":cfg["android"]["adb_timeout_sec"]})
        return
    device=resolve_device(cfg["runtime"]["device"]);print("Device:",device)
    if device.type=="cuda":
        torch.backends.cudnn.benchmark=True;print("GPU:",torch.cuda.get_device_name(0))
    dry=args.dry_run or (cfg["runtime"].get("dry_run",True) and not args.no_dry_run)
    if args.test_control:
        from hcr_ai.android import ADBBridge
        from hcr_ai.control import build_controller,KeyState
        adb=ADBBridge(cfg["runtime"].get("adb_serial"),cfg["android"]["adb_timeout_sec"])
        ctrl=build_controller(cfg,adb,dry_run=False)
        for label,state in [("GAS",KeyState(gas=True)),("BRAKE",KeyState(brake=True)),
                            ("BOTH",KeyState(gas=True,brake=True)),("release",KeyState())]:
            print("[test-control] ->",label);ctrl.apply(state);time.sleep(1)
        ctrl.close();return
    if args.inspect_screen:
        from hcr_ai.android import ADBBridge
        from hcr_ai.session import GameScreenRecognizer
        adb=ADBBridge(cfg["runtime"].get("adb_serial"),cfg["android"]["adb_timeout_sec"]);adb.check()
        obs=GameScreenRecognizer(cfg.get("automation",{})).classify(adb.screenshot())
        print("[screen] state:",obs.screen.value);print("[screen] distance_m:",obs.distance_m)
        print("[screen] coins:",obs.coins);print("[screen] OCR:",obs.text);return
    app=App(cfg,device,dry=dry,no_record=args.no_record)
    print("Hotkeys: F7 auto | F9 manual play | F8 reset | F10 stop",f"(dry_run={dry})")
    app.run(seconds=args.seconds,once=args.once,initial_mode=args.mode)

if __name__=="__main__":main()
