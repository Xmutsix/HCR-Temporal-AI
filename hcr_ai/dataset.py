"""Record and load human-play demos for learning-by-observation.

A demo is a sequence of (frame, keystate) pairs collected while a human plays:
    frame    : RGB uint8 (H, W, 3) at the model's input resolution
    keystate : (gas, brake) as 0/1

No rewards, no game-state recognition -- just pixels and the keys that were held.
The agent learns to reproduce the keys from the pixels (behavioral cloning), and
any understanding of car physics is expected to emerge from enough demos.
"""
from __future__ import annotations

import os
import glob
import cv2
import numpy as np
import torch


class DemoRecorder:
    def __init__(self, width, height, compress_jpeg=False):
        self.width, self.height = width, height
        self.compress = compress_jpeg
        self.frames = []   # list of (H,W,3) uint8, or jpeg bytes if compress
        self.keys = []     # list of (gas, brake)

    def add(self, frame_rgb_uint8, keystate):
        if self.compress:
            bgr = cv2.cvtColor(frame_rgb_uint8, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            self.frames.append(buf.tobytes())
        else:
            self.frames.append(np.ascontiguousarray(frame_rgb_uint8))
        self.keys.append((int(keystate[0]), int(keystate[1])))

    def __len__(self):
        return len(self.frames)

    def clear(self):
        self.frames, self.keys = [], []

    def save(self, path):
        path = str(path)
        if self.compress:
            data = {"frames_jpeg": self.frames,
                    "keys": np.array(self.keys, np.uint8),
                    "meta": {"compress": True, "width": self.width, "height": self.height}}
        else:
            frames = np.stack([np.asarray(f) for f in self.frames])  # (N,H,W,3) uint8
            data = {"frames": torch.from_numpy(frames),
                    "keys": torch.from_numpy(np.array(self.keys, np.uint8)),
                    "meta": {"compress": False, "width": self.width, "height": self.height}}
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(data, path)
        return path


def load_demo_labels(path):
    """Load only action labels and metadata without decoding recorded JPEG frames."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    keys = torch.as_tensor(data["keys"], dtype=torch.uint8)
    return keys


def load_demo(path):
    """Load a demo saved by DemoRecorder. Returns a dict with 'frames' (N,H,W,3)
    uint8 tensor and 'keys' (N,2) uint8 tensor."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data["meta"].get("compress"):
        jpegs = data["frames_jpeg"]
        dec = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in jpegs]
        frames = torch.from_numpy(np.stack([cv2.cvtColor(d, cv2.COLOR_BGR2RGB) for d in dec]))
        keys = data["keys"]
    else:
        frames = data["frames"]
        keys = data["keys"]
    # Compressed recordings store keys as a NumPy array; uncompressed ones
    # store a tensor. Normalize both formats for the trainer.
    keys = torch.as_tensor(keys, dtype=torch.uint8)
    return {"frames": frames, "keys": keys, "meta": data["meta"]}


def iter_demo_paths(directory):
    yield from sorted(glob.glob(os.path.join(str(directory), "*.pt")))
