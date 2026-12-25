import os
import torch

from hcr_ai.checkpoint import load_checkpoint, save_checkpoint


def test_save_keeps_previous_valid_checkpoint_as_backup(tmp_path):
    path = tmp_path / "agent.pt"
    save_checkpoint({"step": 1}, path)
    save_checkpoint({"step": 2}, path)

    current = torch.load(path, map_location="cpu", weights_only=False)
    backup = torch.load(str(path) + ".bak", map_location="cpu", weights_only=False)
    assert current["step"] == 2
    assert backup["step"] == 1


def test_corrupt_primary_recovers_from_backup_and_preserves_corrupt_file(tmp_path):
    path = tmp_path / "agent.pt"
    save_checkpoint({"step": 1}, path)
    save_checkpoint({"step": 2}, path)
    path.write_bytes(b"truncated checkpoint")

    payload, loaded_path, error = load_checkpoint(path, map_location="cpu")

    assert payload["step"] == 1
    assert loaded_path == str(path) + ".bak"
    assert error
    assert not path.exists()
    quarantined = list(tmp_path.glob("agent.pt.corrupt_*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == b"truncated checkpoint"


def test_corrupt_checkpoint_without_backup_returns_none(tmp_path):
    path = tmp_path / "agent.pt"
    path.write_bytes(b"not a torch archive")

    payload, loaded_path, error = load_checkpoint(path, map_location="cpu")

    assert payload is None
    assert loaded_path is None
    assert error
    assert not path.exists()
    assert len(list(tmp_path.glob("agent.pt.corrupt_*"))) == 1


def test_completed_temporary_checkpoint_is_recovered(tmp_path):
    path = tmp_path / "agent.pt"
    temporary = tmp_path / "agent.pt.tmp"
    torch.save({"step": 17}, temporary)

    payload, loaded_path, error = load_checkpoint(path, map_location="cpu")

    assert payload["step"] == 17
    assert loaded_path == str(path)
    assert error is None
    assert path.exists()
    assert not temporary.exists()
