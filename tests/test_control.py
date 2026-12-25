"""Keyboard control: keystate mapping, event transitions, and scrcpy packing."""
import os
import shutil
import socket
import stat
from unittest.mock import patch

import torch

from hcr_ai.control import (
    KeyState, actions_to_keystate, KeyboardController, ScrcpyKeyboardController,
    AdbKeyboardController, ResilientKeyboardController, build_controller,
    launch_scrcpy_server, _scrcpy_version, _find_scrcpy_server,
)
from hcr_ai.listener import PcKeyListener, resolve_keys


class FakeAdb:
    def __init__(self):
        self.calls = []
        self.timeout = 5

    def _base(self):
        return ["adb"]

    def push(self, local, remote):
        self.calls.append(("push", local, remote))

    def forward(self, local, remote):
        self.calls.append(("forward", local, remote))

    def shell(self, *args, check=False):
        self.calls.append(("shell",) + args)
        return ""


def test_find_scrcpy_server_via_env(tmp_path):
    jar = tmp_path / "scrcpy-server"
    jar.write_text("x")
    with patch.dict(os.environ, {"SCRCPY_SERVER_PATH": str(jar)}):
        assert _find_scrcpy_server() == str(jar)


def test_find_scrcpy_server_next_to_exe(tmp_path):
    exe = tmp_path / "scrcpy"
    exe.write_text("x")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    jar = tmp_path / "scrcpy-server"
    jar.write_text("x")
    env = dict(os.environ)
    env["PATH"] = str(tmp_path) + os.pathsep + env.get("PATH", "")
    with patch.dict(os.environ, env, clear=False):
        with patch("shutil.which", return_value=str(exe)):
            assert _find_scrcpy_server() == str(jar)


def test_find_scrcpy_server_missing():
    with patch.dict(os.environ, {}, clear=True):
        with patch("shutil.which", return_value=None):
            assert _find_scrcpy_server() is None


def test_scrcpy_version_parses():
    fake = lambda *a, **k: type("R", (), {"stdout": "scrcpy 2.4\n", "stderr": ""})()
    with patch("subprocess.run", fake):
        assert _scrcpy_version() == "2.4"


def test_scrcpy_version_none_on_failure():
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert _scrcpy_version() is None


def test_launch_scrcpy_server_not_found():
    with patch("hcr_ai.control._find_scrcpy_server", return_value=None):
        assert launch_scrcpy_server(FakeAdb()) is False


def test_launch_scrcpy_server_runs_command(tmp_path):
    jar = tmp_path / "scrcpy-server"
    jar.write_text("x")
    adb = FakeAdb()
    popens = []
    run_result = type("R", (), {"returncode": 0})()
    with patch("hcr_ai.control._find_scrcpy_server", return_value=str(jar)), \
         patch("hcr_ai.control._wait_for_socket", return_value=False), \
         patch("subprocess.run", return_value=run_result), \
         patch("subprocess.Popen", side_effect=lambda *a, **k: popens.append(a) or type("P", (), {"poll": lambda self: 0})()):
        result = launch_scrcpy_server(adb, port=27183, server_jar=str(jar), version="2.4")
    assert result is False  # socket never came up
    assert ("push", str(jar), "/data/local/tmp/scrcpy-server.jar") in adb.calls
    assert ("forward", "tcp:27183", "localabstract:scrcpy") in adb.calls
    assert popens, "expected scrcpy server Popen"
    # control-only server: video disabled, tunnel_forward on
    shell = " ".join(popens[0][0])
    assert "video=false" in shell and "tunnel_forward=true" in shell and "control=true" in shell


def test_build_controller_falls_back_when_launch_fails():
    cfg = {"control": {"backend": "scrcpy", "launch_scrcpy": True,
                       "gas_keycode": 22, "brake_keycode": 21,
                       "scrcpy_host": "127.0.0.1", "scrcpy_port": 27183}}
    with patch("hcr_ai.control.launch_scrcpy_server", return_value=False):
        ctrl = build_controller(cfg, FakeAdb(), dry_run=False)
    assert isinstance(ctrl, ResilientKeyboardController)
    assert isinstance(ctrl._ctrl, AdbKeyboardController)


def test_build_controller_scrcpy_when_socket_up():
    cfg = {"control": {"backend": "scrcpy", "launch_scrcpy": True,
                       "gas_keycode": 22, "brake_keycode": 21,
                       "scrcpy_host": "127.0.0.1", "scrcpy_port": 27183}}

    class FakeSock:
        def __init__(self):
            self.sent = []

        def sendall(self, data):
            self.sent.append(bytes(data))

        def recv(self, n):
            return b""  # handshake read hits EOF -> tolerated

        def settimeout(self, *a):
            pass

        def close(self):
            pass

    with patch("hcr_ai.control.launch_scrcpy_server", return_value=True), \
         patch("socket.create_connection", return_value=FakeSock()):
        ctrl = build_controller(cfg, FakeAdb(), dry_run=False)
    assert isinstance(ctrl, ResilientKeyboardController)
    assert isinstance(ctrl._ctrl, ScrcpyKeyboardController)
    ctrl.apply(KeyState(gas=True))
    assert ctrl._ctrl.sock.sent, "expected a keycode message to be sent"


def test_resilient_rebuilds_on_dead_socket():
    class FakeCtrl(KeyboardController):
        def __init__(self):
            super().__init__(22, 21)
            self.alive = True
            self.calls = []

        def _down(self, kc):
            if not self.alive:
                raise OSError("dead")
            self.calls.append(("down", kc))
            return True

        def _up(self, kc):
            self.calls.append(("up", kc))
            return True

    created = []

    def connect_fn():
        created.append(FakeCtrl())
        return created[-1]

    def adb_fallback_fn():
        raise RuntimeError("adb fallback must not be used here")

    ctrl = ResilientKeyboardController(connect_fn, connect_fn, adb_fallback_fn, 22, 21)
    assert len(created) == 1
    ctrl._down(22)
    assert created[0].calls == [("down", 22)]
    created[0].alive = False          # simulate socket death
    ctrl._down(21)                    # triggers reconnect on next ensure
    ctrl._down(22)
    assert len(created) == 2
    assert created[0].calls == [("down", 22)]
    assert created[1].calls == [("down", 21), ("down", 22)]


def test_find_scrcpy_server_in_project_folder(tmp_path, monkeypatch):
    # User dropped scrcpy-win64-v5.2 inside the project / working directory.
    scrcpy_dir = tmp_path / "scrcpy-win64-v5.2"
    scrcpy_dir.mkdir()
    jar = scrcpy_dir / "scrcpy-server"
    jar.write_text("x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv("SCRCPY_SERVER_PATH", raising=False)
    assert _find_scrcpy_server() == str(jar)


def test_scrcpy_version_from_exe_next_to_jar(tmp_path):
    jar = tmp_path / "scrcpy-server"
    jar.write_text("x")
    (tmp_path / "scrcpy.exe").write_text("x")

    def fake_run(cmd, *a, **k):
        if cmd[0] == "scrcpy":       # not on PATH -> fail
            raise FileNotFoundError()
        return type("R", (), {"stdout": "scrcpy 5.2\n", "stderr": ""})()

    with patch("subprocess.run", side_effect=fake_run), \
         patch("shutil.which", return_value=None):
        assert _scrcpy_version(str(jar)) == "5.2"


def test_scrcpy_version_from_folder_name(tmp_path):
    jar = tmp_path / "scrcpy-win64-v5.2" / "scrcpy-server"
    jar.parent.mkdir()
    jar.write_text("x")

    with patch("subprocess.run", side_effect=FileNotFoundError), \
         patch("shutil.which", return_value=None):
        assert _scrcpy_version(str(jar)) == "5.2"


def test_launch_uses_detected_version(tmp_path):
    jar = tmp_path / "scrcpy-server"
    jar.write_text("x")
    (tmp_path / "scrcpy.exe").write_text("x")
    adb = FakeAdb()
    popens = []

    def fake_run(cmd, *a, **k):
        if cmd[0] == "scrcpy":
            raise FileNotFoundError()
        return type("R", (), {"stdout": "scrcpy 5.2\n", "stderr": ""})()

    with patch("hcr_ai.control._find_scrcpy_server", return_value=str(jar)), \
         patch("hcr_ai.control._wait_for_socket", return_value=False), \
         patch("subprocess.run", side_effect=fake_run), \
         patch("subprocess.Popen", side_effect=lambda *a, **k: popens.append(a) or type("P", (), {"poll": lambda self: 0})()):
        launch_scrcpy_server(adb, port=27183, server_jar=str(jar), version=None)
    shell = " ".join(popens[-1][0])
    assert "5.2" in shell  # detected version passed to the server


def test_resolve_keys_list_and_scalar():
    class K:
        def __init__(self, name):
            self.name = name

        def __eq__(self, o):
            return isinstance(o, K) and o.name == self.name

        def __hash__(self):
            return hash(self.name)

    with patch("hcr_ai.listener.resolve_key", side_effect=lambda n: K(n)):
        assert len(resolve_keys("right")) == 1
        assert len(resolve_keys(["right", "d"])) == 2


def test_listener_accepts_either_bound_key():
    class K:
        def __init__(self, name):
            self.name = name

        def __eq__(self, o):
            return isinstance(o, K) and o.name == self.name

        def __hash__(self):
            return hash(self.name)

    def on_hotkey(name):
        pass

    with patch("hcr_ai.listener.resolve_key", side_effect=lambda n: K(n)):
        lis = PcKeyListener(["right", "d"], ["left", "a"], {}, on_hotkey)
    # primary gas key
    lis._on_press(K("right"))
    assert lis.gas is True
    lis._on_release(K("right"))
    assert lis.gas is False
    # alternate gas key (D)
    lis._on_press(K("d"))
    assert lis.gas is True
    lis._on_release(K("d"))
    assert lis.gas is False
    # alternate brake key (A)
    lis._on_press(K("a"))
    assert lis.brake is True
    lis._on_release(K("a"))
    assert lis.brake is False
    # a key bound to neither pedal does nothing
    lis._on_press(K("x"))
    assert lis.gas is False and lis.brake is False




def test_keystate_roundtrip():
    assert KeyState(True, False).tuple() == (1, 0)
    assert KeyState.from_tuple((0, 1)) == KeyState(False, True)


def test_actions_to_keystate_uses_first_step():
    actions = torch.zeros(1, 12, 2)
    actions[0, 0] = torch.tensor([0.9, 0.1])   # immediate: gas on, brake off
    actions[0, 11] = torch.tensor([0.0, 0.9])  # far future ignored
    state = actions_to_keystate(actions)
    assert state == KeyState(True, False)

    actions[0, 0] = torch.tensor([0.4, 0.6])
    assert actions_to_keystate(actions) == KeyState(False, True)


def test_controller_emits_events_only_on_change():
    events = []

    class Fake(KeyboardController):
        def _down(self, kc):
            events.append(("down", kc))

        def _up(self, kc):
            events.append(("up", kc))

    ctrl = Fake(gas_keycode=22, brake_keycode=21)
    ctrl.apply(KeyState(gas=True))            # down gas
    ctrl.apply(KeyState(gas=True))            # no change
    ctrl.apply(KeyState(gas=True, brake=True))  # down brake
    ctrl.apply(KeyState(gas=False, brake=True))  # up gas
    ctrl.apply(KeyState())                    # up brake
    assert events == [("down", 22), ("down", 21), ("up", 22), ("up", 21)]


def test_scrcpy_sends_big_endian_key_messages():
    sent = []

    class FakeSock:
        def sendall(self, data):
            sent.append(bytes(data))

        def recv(self, n):
            return b""  # tolerate handshake read on the fake socket

        def settimeout(self, *a):
            pass

        def close(self):
            pass

    with patch.object(socket, "create_connection", return_value=FakeSock()):
        ctrl = ScrcpyKeyboardController("h", 1, gas_keycode=22, brake_keycode=21)
        ctrl.apply(KeyState(gas=True))
        ctrl.apply(KeyState(gas=True, brake=True))
        ctrl.apply(KeyState())

    # type=0, action=0(down), keycode=22, repeat=0, meta=0
    down_gas = bytes([0, 0, 0, 0, 0, 0x16, 0, 0, 0, 0, 0, 0, 0, 0])
    down_brake = bytes([0, 0, 0, 0, 0, 0x15, 0, 0, 0, 0, 0, 0, 0, 0])
    up_gas = bytes([0, 1, 0, 0, 0, 0x16, 0, 0, 0, 0, 0, 0, 0, 0])
    up_brake = bytes([0, 1, 0, 0, 0, 0x15, 0, 0, 0, 0, 0, 0, 0, 0])
    assert sent == [down_gas, down_brake, up_gas, up_brake]


def test_listener_keeps_pedal_down_until_all_aliases_are_released():
    class K:
        def __init__(self, name):
            self.name = name

        def __eq__(self, other):
            return isinstance(other, K) and self.name == other.name

        def __hash__(self):
            return hash(self.name)

    with patch("hcr_ai.listener.resolve_key", side_effect=lambda n: K(n)):
        listener = PcKeyListener(["right", "d"], ["left", "a"], {}, lambda name: None)

    listener._on_press(K("right"))
    listener._on_press(K("d"))
    listener._on_release(K("right"))
    assert listener.gas is True
    listener._on_release(K("d"))
    assert listener.gas is False


def test_controller_retries_failed_key_transitions():
    events = []

    class Flaky(KeyboardController):
        def __init__(self):
            super().__init__(22, 21)
            self.fail = True

        def _down(self, kc):
            if self.fail:
                self.fail = False
                return False
            events.append(("down", kc))
            return True

        def _up(self, kc):
            if self.fail:
                self.fail = False
                return False
            events.append(("up", kc))
            return True

    ctrl = Flaky()
    assert ctrl.apply(KeyState(gas=True)) is False
    assert ctrl._prev.gas is False
    assert ctrl.apply(KeyState(gas=True)) is True
    assert ctrl._prev.gas is True
    ctrl.fail = True
    assert ctrl.apply(KeyState(gas=False)) is False
    assert ctrl._prev.gas is True
    assert ctrl.apply(KeyState(gas=False)) is True
    assert ctrl._prev.gas is False
    assert events == [("down", 22), ("up", 22)]
