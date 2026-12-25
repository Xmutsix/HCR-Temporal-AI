"""Demo recording round-trips through disk."""
import numpy as np
import torch

from hcr_ai.dataset import DemoRecorder, load_demo, load_demo_labels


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


def test_compressed_demo_roundtrip_normalizes_keys(tmp_path):
    rec = DemoRecorder(width=32, height=24, compress_jpeg=True)
    for i in range(4):
        frame = np.full((24, 32, 3), i * 40, dtype=np.uint8)
        rec.add(frame, (i % 2, (i + 1) % 2))

    path = rec.save(tmp_path / "compressed_demo.pt")
    demo = load_demo(path)
    assert isinstance(demo["frames"], torch.Tensor)
    assert isinstance(demo["keys"], torch.Tensor)
    assert demo["frames"].shape == (4, 24, 32, 3)
    assert demo["keys"].shape == (4, 2)
    assert demo["keys"].dtype == torch.uint8
    assert demo["keys"].tolist() == [[0, 1], [1, 0], [0, 1], [1, 0]]



def test_load_demo_labels_does_not_require_frame_decode(tmp_path):
    rec = DemoRecorder(width=32, height=24, compress_jpeg=True)
    for i in range(3):
        frame = np.full((24, 32, 3), i * 50, dtype=np.uint8)
        rec.add(frame, (i % 2, (i + 1) % 2))
    path = rec.save(tmp_path / "labels_only.pt")

    labels = load_demo_labels(path)
    assert labels.dtype == torch.uint8
    assert labels.shape == (3, 2)
    assert labels.tolist() == [[0, 1], [1, 0], [0, 1]]
