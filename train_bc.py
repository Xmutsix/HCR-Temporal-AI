"""Standalone behavioral-cloning training (same trainer the hotkey uses).

Run after collecting demos in RECORD mode:
    python train_bc.py --config config/default.yaml --epochs 10
"""
import argparse
import threading

import yaml

from hcr_ai.agent import HCRTemporalAgent
from hcr_ai.device import resolve_device
from hcr_ai.training import BehavioralCloningTrainer


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dataset-dir", default=None,
                        help="override config dataset.dir")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset_dir:
        cfg["dataset"]["dir"] = args.dataset_dir
    device = args.device or cfg["runtime"]["device"]
    device = resolve_device(device)
    if device.type == "cuda":
        import torch
        torch.backends.cudnn.benchmark = True

    agent = HCRTemporalAgent(cfg)
    trainer = BehavioralCloningTrainer(agent, cfg, device)
    stop = threading.Event()
    trainer.run(stop, max_epochs=args.epochs)


if __name__ == "__main__":
    main()
