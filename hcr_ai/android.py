import subprocess
import numpy as np
import cv2

class ADBBridge:
    def __init__(self, serial=None, timeout=5):
        self.serial, self.timeout = serial, timeout

    def _base(self):
        cmd = ["adb"]
        if self.serial:
            cmd += ["-s", self.serial]
        return cmd

    def check(self):
        result = subprocess.run(self._base() + ["get-state"], capture_output=True,
                                text=True, timeout=self.timeout)
        if result.returncode:
            raise RuntimeError(f"ADB device unavailable: {result.stderr.strip()}")
        return result.stdout.strip()

    def screenshot(self):
        result = subprocess.run(self._base() + ["exec-out", "screencap", "-p"],
                                capture_output=True, timeout=self.timeout)
        if result.returncode or not result.stdout:
            raise RuntimeError("ADB screenshot failed")
        frame = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Could not decode Android screenshot")
        return frame

    def tap(self, x, y):
        """Tap an absolute screen pixel through Android input."""
        x, y = int(x), int(y)
        if x < 0 or y < 0:
            raise ValueError("tap coordinates must be non-negative")
        subprocess.run(self._base() + ["shell", "input", "tap", str(x), str(y)],
                       check=True, capture_output=True, timeout=self.timeout)

    def tap_normalized(self, x, y, width, height):
        """Tap normalized [0,1] coordinates using the current frame dimensions."""
        if not (0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0):
            raise ValueError("normalized tap coordinates must be within [0, 1]")
        if int(width) <= 0 or int(height) <= 0:
            raise ValueError("screen dimensions must be positive")
        self.tap(round(float(x) * (int(width) - 1)),
                 round(float(y) * (int(height) - 1)))

    def keyevent(self, keycode):
        """Send one key press+release (a tap). Use scrcpy for real key holds."""
        subprocess.run(self._base() + ["shell", "input", "keyevent", str(int(keycode))],
                       check=True, capture_output=True, timeout=self.timeout)

    def forward(self, local, remote):
        subprocess.run(self._base() + ["forward", local, remote], check=True,
                       capture_output=True, timeout=self.timeout)

    def push(self, local, remote):
        subprocess.run(self._base() + ["push", local, remote], check=True,
                       capture_output=True, timeout=self.timeout)

    def shell(self, *args, check=False):
        """Run `adb shell <args>`; returns combined stdout. Best-effort by default."""
        result = subprocess.run(self._base() + ["shell", *args], capture_output=True,
                                text=True, timeout=self.timeout)
        if check and result.returncode:
            raise RuntimeError(f"adb shell {' '.join(args)!r} failed: {result.stderr.strip()}")
        return result.stdout
