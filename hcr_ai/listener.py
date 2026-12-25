"""Listen to the PC keyboard: capture the human's pedal presses and hotkeys.

The PC is the "keyboard" for the phone (see control.py). While you play, this
listener tells the loop which pedals are held so it can both forward them to the
phone and record them as training labels. Hotkeys drive the mode state machine
(record / train / play / reset / stop).

pynput is imported lazily so the rest of the package imports fine on a headless
machine (e.g. CI / the sandbox) where no display is available.
"""
from __future__ import annotations

_SPECIAL = {
    "right": "Key.right", "left": "Key.left", "up": "Key.up", "down": "Key.down",
    "space": "Key.space", "enter": "Key.enter", "shift": "Key.shift",
    "esc": "Key.esc", "f5": "Key.f5", "f6": "Key.f6", "f8": "Key.f8",
    "f9": "Key.f9", "f10": "Key.f10",
}


def resolve_key(name):
    """Map a config key name to a pynput key object."""
    from pynput.keyboard import Key, KeyCode
    key = (name or "").lower()
    if key in _SPECIAL:
        obj = Key
        for part in _SPECIAL[key].split(".")[1:]:
            obj = getattr(obj, part)
        return obj
    if len(key) == 1:
        return KeyCode.from_char(key)
    raise ValueError(f"unknown key name: {name!r}")


def resolve_keys(spec):
    """A pedal may be bound to one key (str) or several (list). Returns a list."""
    if isinstance(spec, (list, tuple)):
        return [resolve_key(s) for s in spec]
    return [resolve_key(spec)]


class PcKeyListener:
    """Background keyboard listener for pedal state and named hotkeys."""

    def __init__(self, gas_key, brake_key, hotkeys, on_hotkey):
        self._gas = set(resolve_keys(gas_key))
        self._brake = set(resolve_keys(brake_key))
        self._hotkeys = {name: resolve_key(key) for name, key in hotkeys.items()}
        self._rev = {key: name for name, key in self._hotkeys.items()}
        self._on_hotkey = on_hotkey
        self._gas_down = set()
        self._brake_down = set()
        self.gas = False
        self.brake = False
        self._listener = None

    def start(self):
        from pynput.keyboard import Listener
        self._listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.start()

    def stop(self):
        if self._listener is not None:
            self._listener.stop()

    def state(self):
        return (self.gas, self.brake)

    def _on_press(self, key):
        name = self._rev.get(key)
        if name is not None:
            self._on_hotkey(name)
            return
        if key in self._gas:
            self._gas_down.add(key)
            self.gas = bool(self._gas_down)
        if key in self._brake:
            self._brake_down.add(key)
            self.brake = bool(self._brake_down)

    def _on_release(self, key):
        if key in self._gas:
            self._gas_down.discard(key)
            self.gas = bool(self._gas_down)
        if key in self._brake:
            self._brake_down.discard(key)
            self.brake = bool(self._brake_down)
