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
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

# scrcpy control message: TYPE_INJECT_KEYCODE = 0, action 0=down 1=up.
# The server parses the 32-bit fields big-endian (see scrcpy util/read32).
_KEYCODE_MSG = struct.Struct(">bbiii")  # type, action, keycode, repeat, meta_state
TYPE_INJECT_KEYCODE = 0
ACTION_DOWN, ACTION_UP = 0, 1

# Where the scrcpy server's stdout/stderr is logged (for diagnosis).
SCRCPY_LOG_PATH = os.path.join(tempfile.gettempdir(), "hcr_scrcpy_server.log")


def _tail_log(path, n=25):
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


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
        """Apply only state transitions that the backend accepted.

        A failed socket send must not be recorded as a successful key transition:
        otherwise the pump believes a pedal is held/released and never retries.
        Backends may return None (legacy no-op implementations); only explicit
        False means failure.
        """
        changed = False
        all_sent = True
        for pedal, keycode in (("gas", self.gas_kc), ("brake", self.brake_kc)):
            desired = bool(getattr(state, pedal))
            previous = bool(getattr(self._prev, pedal))
            if desired == previous:
                continue
            changed = True
            result = self._down(keycode) if desired else self._up(keycode)
            if result is not False:
                setattr(self._prev, pedal, desired)
            else:
                all_sent = False
        # A partial two-pedal transition is not reported as a full success.
        return changed and all_sent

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
        return True

    def _up(self, keycode):
        # keyevent is a tap (press+release), so there is no held key to release.
        return True


class ScrcpyKeyboardController(KeyboardController):
    """Sends real key-down / key-up over the scrcpy control socket."""

    def __init__(self, host, port, gas_keycode, brake_keycode, timeout=5.0):
        super().__init__(gas_keycode, brake_keycode)
        self.sock = socket.create_connection((host, port), timeout)
        # Short timeout just for the connect-handshake read; blocking afterwards.
        self.sock.settimeout(0.5)
        self.alive = True
        self._read_handshake()
        self.sock.settimeout(None)

    def _read_handshake(self):
        """Drain the device-name + screen-size message the server sends on connect.

        On some server builds the control socket is closed if the client never
        reads it, so we consume it with a short timeout and tolerate its absence
        (in control-only mode the server may not send one)."""
        try:
            (nlen,) = struct.unpack(">I", self._recv_exact(4))
            if nlen:
                self._recv_exact(nlen)
            self._recv_exact(8)  # width (u32) + height (u32)
        except OSError:
            pass

    def _recv_exact(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("scrcpy control socket closed during handshake")
            buf += chunk
        return buf

    def _send(self, keycode, action):
        try:
            self.sock.sendall(_KEYCODE_MSG.pack(TYPE_INJECT_KEYCODE, action,
                                                int(keycode), 0, 0))
            return True
        except OSError:
            self.alive = False
            return False

    def _down(self, keycode):
        return self._send(keycode, ACTION_DOWN)

    def _up(self, keycode):
        return self._send(keycode, ACTION_UP)

    def close(self):
        self.alive = False
        try:
            self.sock.close()
        except OSError:
            pass


def _scrcpy_version(server_jar=None):
    """Detect the installed scrcpy version. Tries, in order:
    1. `scrcpy --version` on PATH,
    2. the scrcpy executable sitting next to the server jar (even if not on PATH),
    3. a version number embedded in the folder name (e.g. scrcpy-win64-v5.2)."""
    def _from_text(text):
        m = re.search(r"(\d+\.\d+(?:\.\d+)?)", text)
        return m.group(1) if m else None

    try:
        out = subprocess.run(["scrcpy", "--version"], capture_output=True,
                             text=True, timeout=10)
        v = _from_text(out.stdout + out.stderr)
        if v:
            return v
    except Exception:  # noqa: BLE001
        pass
    if server_jar:
        for name in ("scrcpy.exe", "scrcpy"):
            exe = os.path.join(os.path.dirname(server_jar), name)
            if os.path.exists(exe):
                try:
                    out = subprocess.run([exe, "--version"], capture_output=True,
                                         text=True, timeout=10)
                    v = _from_text(out.stdout + out.stderr)
                    if v:
                        return v
                except Exception:  # noqa: BLE001
                    pass
        v = _from_text(os.path.dirname(server_jar))
        if v:
            return v
    return None


def _find_scrcpy_server():
    """Locate scrcpy's server binary (jar). Checks env override, the dir next to
    the scrcpy executable, common Program Files / system paths, the project /
    working directory and Desktop / Documents, and top-level unzipped scrcpy
    folders (e.g. scrcpy-win64-v5.2)."""
    env = os.environ.get("SCRCPY_SERVER_PATH")
    if env and os.path.exists(env):
        return env
    candidates = [
        r"C:\Program Files\scrcpy\scrcpy-server",
        r"C:\Program Files (x86)\scrcpy\scrcpy-server",
        os.path.expanduser(r"~\scrcpy\scrcpy-server"),
        "/usr/lib/scrcpy/scrcpy-server",
        "/opt/scrcpy/scrcpy-server",
        "/usr/local/share/scrcpy/scrcpy-server",
    ]
    for exe_name in ("scrcpy", "scrcpy-server"):
        exe = shutil.which(exe_name)
        if exe:
            candidates.append(os.path.join(os.path.dirname(exe), "scrcpy-server"))
    # Roots whose top-level `scrcpy*` folders we scan (covers e.g. a user who
    # dropped scrcpy-win64-vX.Y inside the project folder or on the Desktop).
    roots = [os.environ.get("ProgramFiles"),
             os.environ.get("ProgramFiles(x86)"),
             os.environ.get("LOCALAPPDATA"),
             os.path.expanduser("~"),
             os.path.expanduser("~/Desktop"),
             os.path.expanduser("~/Documents"),
             os.getcwd(),
             os.path.dirname(os.getcwd())]
    for base in roots:
        if not base or not os.path.isdir(base):
            continue
        try:
            for entry in os.listdir(base):
                if entry.lower().startswith("scrcpy"):
                    candidates.append(os.path.join(base, entry, "scrcpy-server"))
        except OSError:
            pass
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _wait_for_socket(host, port, timeout):
    """Poll until the TCP socket accepts a connection (or timeout)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def launch_scrcpy_server(adb, port=27183, server_jar=None, version=None, max_size=0,
                         poll=12.0, log_path=None, keyboard_mode="sdk"):
    """Push and start the scrcpy control server, forward a local TCP port, so the
    control socket is reachable at 127.0.0.1:<port>. Best-effort; warns clearly
    on failure and returns True only if the socket actually came up.

    The game is still shown on the PHONE -- this server is control-only (no video),
    so you do NOT need to run the scrcpy app separately (and shouldn't: two servers
    can't share the abstract socket).
    """
    if server_jar is None:
        server_jar = _find_scrcpy_server()
    if not server_jar or not os.path.exists(server_jar):
        print("[scrcpy] WARNING: scrcpy server binary (scrcpy-server) not found.\n"
              "         Install scrcpy (https://github.com/Genymobile/scrcpy) so that\n"
              "         'scrcpy' is on PATH, or set control.scrcpy_server to its path.\n"
              "         Falling back to ADB taps (no key holds).")
        return False
    if version is None:
        detected = _scrcpy_version(server_jar)
        if detected:
            version = detected
        else:
            version = "2.4"
            print("[scrcpy] NOTE: could not auto-detect scrcpy version; using '2.4'.\n"
                  "         If key injection misbehaves, set control.scrcpy_version to your\n"
                  "         scrcpy version explicitly (e.g. \"5.2\").")
    # Log the server's stdout/stderr so a device-side crash is diagnosable.
    if log_path is None:
        log_path = SCRCPY_LOG_PATH
    logf = open(log_path, "w", buffering=1)
    try:
        # Kill any scrcpy server left over from a previous run. Two servers cannot
        # share the abstract socket `scrcpy`, and connecting to a stale/zombie one
        # is exactly what makes the control socket accept then die on first input.
        try:
            adb.shell("pkill", "-f", "scrcpy.Server")
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
        adb.push(server_jar, "/data/local/tmp/scrcpy-server.jar")
        # Recreate the forward; drop any stale one first (port may be in use).
        try:
            subprocess.run(adb._base() + ["forward", "--remove", f"tcp:{port}"],
                           capture_output=True, timeout=adb.timeout)
        except Exception:  # noqa: BLE001
            pass
        adb.forward(f"tcp:{port}", "localabstract:scrcpy")
        cmd = ["shell", "CLASSPATH=/data/local/tmp/scrcpy-server.jar", "app_process", "/",
               "com.genymobile.scrcpy.Server", str(version),
               "tunnel_forward=true", "video=false", "audio=false", "control=true",
               # scrcpy 4.x no longer accepts the legacy keyboard= option.
               # Injected Android keycodes use the control protocol directly.
               "cleanup=false", f"max_size={max_size}"]
        subprocess.Popen(adb._base() + cmd, stdout=logf, stderr=logf)
        print(f"[scrcpy] launching control server (scrcpy {version}) -> tcp:{port}\n"
              f"         [{server_jar}]\n         server log -> {log_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[scrcpy] WARNING: failed to launch server: {exc}\n"
              f"         Falling back to ADB taps (no key holds).")
        return False
    finally:
        try:
            logf.close()
        except OSError:
            pass
    if _wait_for_socket("127.0.0.1", port, poll):
        print(f"[scrcpy] control socket is UP at 127.0.0.1:{port}")
        return True
    print(f"[scrcpy] WARNING: socket 127.0.0.1:{port} did not open within {poll:.0f}s.\n"
          f"         The server likely failed to start on the device. Server log:\n"
          f"         --- {log_path} ---\n{_tail_log(log_path)}\n"
          f"         Check 'adb devices' / 'adb logcat -s Scrcpy'.")
    return False


def _connect_scrcpy(host, port, gas_kc, brake_kc, retries=5, delay=0.2):
    last = None
    for _ in range(retries):
        try:
            return ScrcpyKeyboardController(host, port, gas_kc, brake_kc, timeout=2.0)
        except OSError as exc:
            last = exc
            time.sleep(delay)
    raise last


class ResilientKeyboardController(KeyboardController):
    """Wraps a delegate controller and rebuilds it if the connection dies.

    Recovery order on a dead socket (the app never crashes, control stays as
    stable as possible):
      1. reconnect to the EXISTING scrcpy server (cheap, no restart),
      2. if that keeps failing, re-launch the scrcpy server and reconnect,
      3. if that also fails, fall back to ADB key taps (which can't hold a pedal).

    Because step 1 reconnects instead of killing the server, a transient socket
    drop no longer tears down the whole control path on every key release.
    """

    def __init__(self, connect_fn, relaunch_fn, adb_fallback_fn, gas_keycode,
                 brake_keycode, cooldown=2.0):
        super().__init__(gas_keycode, brake_keycode)
        self._connect_fn = connect_fn
        self._relaunch_fn = relaunch_fn
        self._adb_fallback_fn = adb_fallback_fn
        self._cooldown = cooldown
        self._dead_since = 0.0
        self._ctrl = None
        self._rebuild()

    def _rebuild(self):
        try:
            self._ctrl = self._connect_fn()
        except Exception:  # noqa: BLE001
            self._ctrl = None
        if self._ctrl is None:
            try:
                self._ctrl = self._relaunch_fn()
            except Exception:  # noqa: BLE001
                self._ctrl = None
        if self._ctrl is None:
            self._ctrl = self._adb_fallback_fn()
            tail = _tail_log(SCRCPY_LOG_PATH)
            msg = ("[control] WARNING: scrcpy control connection lost; falling back "
                   "to ADB taps (no key holds).")
            if tail.strip():
                msg += f"\n[scrcpy] last server log:\n{tail}"
            print(msg)
        else:
            print(f"[control] control connection ready ({type(self._ctrl).__name__}).")
        return self._ctrl

    def _ensure(self):
        ctrl = self._ctrl
        if ctrl is None or getattr(ctrl, "alive", True) is False:
            now = time.time()
            if now - self._dead_since >= self._cooldown:
                self._dead_since = now
                return self._rebuild()
        return self._ctrl

    def _down(self, keycode):
        ctrl = self._ensure()
        if ctrl is None:
            return False
        try:
            return ctrl._down(keycode)
        except OSError:
            ctrl.alive = False
            return False

    def _up(self, keycode):
        ctrl = self._ensure()
        if ctrl is None:
            return False
        try:
            return ctrl._up(keycode)
        except OSError:
            ctrl.alive = False
            return False

    def close(self):
        if self._ctrl is not None:
            self._ctrl.close()


def build_controller(cfg, adb, dry_run=False):
    """Create the right controller. The scrcpy backend returns a *resilient*
    wrapper: on a dropped socket it reconnects to the existing scrcpy server,
    re-launches it only as a last resort, and only falls back to ADB taps (which
    can't hold a pedal) if reconnection keeps failing. The app never crashes on
    a dead socket."""
    c = cfg["control"]
    if dry_run or c.get("backend", "null") == "null":
        return NullController()
    gas_kc, brake_kc = c["gas_keycode"], c["brake_keycode"]
    backend = c.get("backend", "scrcpy")

    if backend == "adb":
        return AdbKeyboardController(adb, gas_kc, brake_kc)
    if backend == "scrcpy":
        host = c.get("scrcpy_host", "127.0.0.1")
        port = int(c.get("scrcpy_port", 27183))
        server_jar = c.get("scrcpy_server")
        version = c.get("scrcpy_version")
        launch = c.get("launch_scrcpy", True)
        keyboard_mode = c.get("keyboard_mode", "sdk")

        def connect_fn():
            return _connect_scrcpy(host, port, gas_kc, brake_kc)

        def relaunch_fn():
            launch_scrcpy_server(adb, port, server_jar, version,
                                 keyboard_mode=keyboard_mode)
            try:
                return _connect_scrcpy(host, port, gas_kc, brake_kc)
            except OSError:
                return None

        def adb_fallback_fn():
            print("[control] scrcpy socket unavailable -> ADB taps (no holds).")
            return AdbKeyboardController(adb, gas_kc, brake_kc)

        # Bring the server up once now (if we manage it) so the first connect
        # succeeds quickly instead of waiting for a relaunch.
        if launch:
            launch_scrcpy_server(adb, port, server_jar, version,
                                 keyboard_mode=keyboard_mode)
        return ResilientKeyboardController(connect_fn, relaunch_fn,
                                           adb_fallback_fn, gas_kc, brake_kc)
    raise ValueError(f"unknown control backend: {backend}")
