"""Crash-safe loading and saving for PyTorch checkpoints."""
from __future__ import annotations

import datetime
import os
import shutil
import torch


def _quarantine(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    target = f"{path}.corrupt_{stamp}"
    suffix = 1
    while os.path.exists(target):
        target = f"{path}.corrupt_{stamp}_{suffix}"
        suffix += 1
    os.replace(path, target)
    return target


def load_checkpoint(path: str, map_location="cpu"):
    """Return (payload, loaded_path, primary_error); never destroy a bad file.

    A valid .bak is preferred over silently starting with random model weights.
    """
    path = os.fspath(path)
    backup = path + ".bak"
    primary_error = None

    if os.path.exists(path):
        try:
            return torch.load(path, map_location=map_location, weights_only=False), path, None
        except Exception as exc:
            primary_error = f"{type(exc).__name__}: {exc}"
            quarantined = _quarantine(path)
            print(f"[checkpoint] CORRUPT primary preserved as {quarantined}: {primary_error}")

    if os.path.exists(backup):
        try:
            payload = torch.load(backup, map_location=map_location, weights_only=False)
            print(f"[checkpoint] RECOVERED from backup: {backup}")
            return payload, backup, primary_error
        except Exception as exc:
            backup_error = f"{type(exc).__name__}: {exc}"
            quarantined = _quarantine(backup)
            print(f"[checkpoint] CORRUPT backup preserved as {quarantined}: {backup_error}")
            if primary_error is None:
                primary_error = backup_error

    return None, None, primary_error


def save_checkpoint(payload, path: str):
    """Write, verify, then atomically replace; retain the previous valid file."""
    path = os.fspath(path)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    temporary = path + ".tmp"
    backup = path + ".bak"

    try:
        if os.path.exists(temporary):
            os.remove(temporary)
        torch.save(payload, temporary)

        # Verify the completed archive before it can replace the last good file.
        torch.load(temporary, map_location="cpu", weights_only=False)

        if os.path.exists(path):
            try:
                torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                quarantined = _quarantine(path)
                print(f"[checkpoint] previous primary was invalid; preserved as {quarantined}")
            else:
                backup_tmp = backup + ".tmp"
                shutil.copy2(path, backup_tmp)
                os.replace(backup_tmp, backup)

        os.replace(temporary, path)
    except Exception:
        # Keep the temporary file for diagnosis/recovery; never replace the primary
        # unless serialization and verification both completed successfully.
        raise
