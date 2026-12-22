import argparse, time
import yaml
import cv2
import numpy as np
import torch
from hcr_ai.device import resolve_device
from hcr_ai.android import ADBBridge
from hcr_ai.agent import HCRTemporalAgent

def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def preprocess(frame, width, height, device):
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    arr = np.ascontiguousarray(frame.transpose(2, 0, 1))
    return torch.from_numpy(arr).float().div_(255).unsqueeze(0).to(device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg["runtime"]["device"])
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    adb = ADBBridge(cfg["runtime"].get("adb_serial"), cfg["android"]["adb_timeout_sec"])
    adb.check()
    agent = HCRTemporalAgent(cfg).to(device).eval()
    end = time.time() + args.seconds
    n = 0
    while True:
        frame = adb.screenshot()
        x = preprocess(frame, cfg["runtime"]["image_width"],
                       cfg["runtime"]["image_height"], device)
        with torch.inference_mode():
            result = agent.act(x)
        gaze = result["gaze"]["center"][0].cpu().numpy()
        scale = float(result["gaze"]["scale"][0, 0].cpu())
        action = result["actions"][0, 0].cpu().numpy()
        print(f"{n:04d} gaze=({gaze[0]:.2f},{gaze[1]:.2f}) scale={scale:.2f} "
              f"throttle={action[0]:.2f} brake={action[1]:.2f}")
        dry = args.dry_run or cfg["runtime"].get("dry_run", True)
        if not dry:
            # Untrained policy: experimental only. Do not use for unattended play.
            if action[0] > action[1] and action[0] > 0.55:
                adb.swipe_hold(*cfg["android"]["gas_xy"],
                               cfg["android"]["press_duration_ms"])
            elif action[1] > 0.65:
                adb.swipe_hold(*cfg["android"]["brake_xy"],
                               cfg["android"]["press_duration_ms"])
        n += 1
        if args.once or time.time() >= end:
            break

if __name__ == "__main__":
    main()
