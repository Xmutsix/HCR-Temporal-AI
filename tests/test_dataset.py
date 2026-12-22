"""Demo recording round-trips through disk."""
import numpy as np
import torch

from hcr_ai.dataset import DemoRecorder, load_demo


def test_demo_recorder_roundtrip(tmp_path):
    rec = DemoRecorder(width=640, height=360)
    frame = (np.random.rand(360, 640, 3) * 255).astype(np.uint8)
    rec.add(frame, (1, 0))
    rec.add(frame, (0, 1))
    assert len(rec) == 2

    path = rec.save(tmp_path / "demo.pt")
    demo = load_demo(path)
    assert demo["frames"].shape == (2, 360, 640, 3)
    assert demo["frames"].dtype == torch.uint8
    assert demo["keys"].shape == (2, 2)
    assert demo["keys"][0].tolist() == [1, 0]
    assert demo["keys"][1].tolist() == [0, 1]
