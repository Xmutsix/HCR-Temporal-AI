"""Keyboard control of the phone (replaces the old touch/swipe approach).

Why keyboard and not touch:
- HCR2's screen is split into two pedals, but the game also responds to a
  keyboard. Keyboard is better because the two pedals can be held *simultaneously*
  (gas + brake for stops/air tricks), which touch can only fake with two fingers.
- Our diffusion policy already outputs two independent signals (throttle, brake),
  so each maps cleanly to one key held down or released.

The controls we care about (Android keycodes, configurable):
    gas   -> KEYCODE_DPAD_RIGHT (22)   (also D on desktop HCR2)
    brake -> KEYCODE_DPAD_LEFT  (21)   (also A on desktop HCR2)

Holding a key needs real key-down / key-up events. `adb shell input keyevent`
only does a tap, so for proper holds we talk to the scrcpy control socket, which
supports separate down/up messages with low latency. ADB tap is kept as a debug
fallback.
"""
from __future__ import annotations

import os
import shutil
import socket
import struct
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

# scrcpy control message: TYPE_INJECT_KEYCODE = 0, action 0=down 1=up.
# The server parses the 32-bit fields big-endian (see scrcpy util/read32).
_KEYCODE_MSG = struct.Struct(">bbiii")  # type, action, keycode, repeat, meta_state
TYPE_INJECT_KEYCODE = 0
ACTION_DOWN, ACTION_UP = 0, 1


@dataclass
class KeyState:
    """Which pedals are currently held. Mirrors the policy's {throttle, brake}."""
    gas: bool = False
    brake: bool = False

    def tuple(self):
        return (int(self.gas), int(self.brake))

    @classmethod
    def from_tuple(cls, t):
        return cls(bool(t[0]), bool(t[1]))


def actions_to_keystate(actions, threshold=0.5):
    """Map a policy plan (B, horizon, 2) to the immediate key state (gas, brake).

    We use the first step of the plan as the action to apply right now.
    """
    a = actions[0, 0]
    return KeyState(gas=bool(a[0] > threshold), brake=bool(a[1] > threshold))


class KeyboardController(ABC):
    """Sends the desired pedal state, emitting key events only on changes."""

    def __init__(self, gas_keycode, brake_keycode):
        self.gas_kc, self.brake_kc = int(gas_keycode), int(brake_keycode)
        self._prev = KeyState()

    def apply(self, state: KeyState):
        if state.gas and not self._prev.gas:
            self._down(self.gas_kc)
        elif not state.gas and self._prev.gas:
            self._up(self.gas_kc)
        if state.brake and not self._prev.brake:
            self._down(self.brake_kc)
        elif not state.brake and self._prev.brake:
            self._up(self.brake_kc)
        self._prev = KeyState(state.gas, state.brake)

    @abstractmethod
    def _down(self, keycode: int): ...

    @abstractmethod
    def _up(self, keycode: int): ...

    def close(self):
        pass


class NullController(KeyboardController):
    """Does nothing. Used in dry-run / headless so the loop still runs."""

    def __init__(self):
        super().__init__(0, 0)

    def _down(self, keycode):
        pass

    def _up(self, keycode):
        pass


class AdbKeyboardController(KeyboardController):
    """Fallback that taps keys via `adb shell input keyevent`.

    Limitation: a tap is press+release, so it cannot *hold* a pedal. Use scrcpy
    for real play. Good enough to verify wiring.
    """

    def __init__(self, adb, gas_keycode, brake_keycode):
        super().__init__(gas_keycode, brake_keycode)
        self.adb = adb

    def _down(self, keycode):
        self.adb.keyevent(keycode)

    def _up(self, keycode):
        # Cannot release a tap; the game treats a brief tap as a short press.
        pass


class ScrcpyKeyboardController(KeyboardController):
    """Sends real key-down / key-up over the scrcpy control socket."""

    def __init__(self, host, port, gas_keycode, brake_keycode, timeout=5.0):
        super().__init__(gas_keycode, brake_keycode)
        self.sock = socket.create_connection((host, port), timeout)

    def _send(self, keycode, action):
        self.sock.sendall(_KEYCODE_MSG.pack(TYPE_INJECT_KEYCODE, action,
                                            int(keycode), 0, 0))

    def _down(self, keycode):
        self._send(keycode, ACTION_DOWN)

    def _up(self, keycode):
        self._send(keycode, ACTION_UP)

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _find_scrcpy_server():
    """Locate scrcpy's server binary in common install locations."""
    candidates = [
        r"C:\Program Files\scrcpy\scrcpy-server",
        r"C:\Program Files (x86)\scrcpy\scrcpy-server",
        os.path.expanduser(r"~\scrcpy\scrcpy-server"),
        "/usr/lib/scrcpy/scrcpy-server",
        "/opt/scrcpy/scrcpy-server",
        "/usr/local/share/scrcpy/scrcpy-server",
    ]
    exe = shutil.which("scrcpy")
    if exe:
        candidates.append(os.path.join(os.path.dirname(exe), "scrcpy-server"))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def launch_scrcpy_server(adb, port=27183, server_jar=None, version="2.4", max_size=0):
    """Push and start the scrcpy server, forward a local TCP port, so the control
    socket is reachable at 127.0.0.1:<port>. Best-effort; warns on failure.

    The exact server command is scrcpy-version specific -- set `scrcpy_version` in
    config if your version differs. Returns True if it attempted to start.
    """
    if server_jar is None:
        server_jar = _find_scrcpy_server()
    if not server_jar or not os.path.exists(server_jar):
        print("[scrcpy] WARNING: scrcpy server binary not found; cannot auto-launch.\n"
              "         Start scrcpy's control server manually (see README) or set\n"
              "         control.scrcpy_server to its path.")
        return False
    try:
        adb.push(server_jar, "/data/local/tmp/scrcpy-server.jar")
        adb.forward(f"tcp:{port}", "localabstract:scrcpy")
        cmd = ["shell", "CLASSPATH=/data/local/tmp/scrcpy-server.jar", "app_process", "/",
               "com.genymobile.scrcpy.Server", str(version),
               "tunnel_forward=true", "audio=false", "control=true",
               "cleanup=false", f"max_size={max_size}", "raw_stream=true"]
        subprocess.Popen(adb._base() + cmd, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        print(f"[scrcpy] launched server (version {version}) -> tcp:{port}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[scrcpy] WARNING: failed to launch server: {exc}")
        return False


def _connect_scrcpy(host, port, gas_kc, brake_kc, retries=15, delay=0.5):
    last = None
    for _ in range(retries):
        try:
            return ScrcpyKeyboardController(host, port, gas_kc, brake_kc, timeout=2.0)
        except OSError as exc:
            last = exc
            time.sleep(delay)
    raise last


def build_controller(cfg, adb, dry_run=False):
    """Create the right controller. Never crashes on a missing scrcpy socket: it
    falls back to ADB key taps (which can't hold a pedal) and tells you why."""
    c = cfg["control"]
    if dry_run or c.get("backend", "null") == "null":
        return NullController()
    gas_kc, brake_kc = c["gas_keycode"], c["brake_keycode"]
    backend = c.get("backend", "scrcpy")

    def adb_fallback(reason):
        print(f"[control] WARNING: {reason}")
        print("[control] Falling back to ADB keyevent taps. Taps cannot HOLD a pedal,\n"
              "         so sustained gas/brake won't register as a hold. For proper\n"
              "         control, start scrcpy's control server (set control.launch_scrcpy:\n"
              "         true, or run it manually -- see README).")
        return AdbKeyboardController(adb, gas_kc, brake_kc)

    if backend == "adb":
        return AdbKeyboardController(adb, gas_kc, brake_kc)
    if backend == "scrcpy":
        host = c.get("scrcpy_host", "127.0.0.1")
        port = int(c.get("scrcpy_port", 27183))
        if c.get("launch_scrcpy"):
            launch_scrcpy_server(adb, port, c.get("scrcpy_server"),
                                 c.get("scrcpy_version", "2.4"))
        try:
            return _connect_scrcpy(host, port, gas_kc, brake_kc)
        except OSError as exc:
            return adb_fallback(f"scrcpy control socket {host}:{port} not reachable ({exc}).")
    raise ValueError(f"unknown control backend: {backend}")
