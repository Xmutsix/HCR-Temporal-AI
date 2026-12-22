"""Keyboard control: keystate mapping, event transitions, and scrcpy packing."""
import socket
from unittest.mock import patch

import torch

from hcr_ai.control import (
    KeyState, actions_to_keystate, KeyboardController, ScrcpyKeyboardController,
)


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
