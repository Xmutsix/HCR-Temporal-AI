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

    def swipe_hold(self, x, y, duration_ms=100):
        # MVP approximation only; not a persistent press/release transport.
        subprocess.run(self._base() + ["shell", "input", "swipe", str(int(x)),
                       str(int(y)), str(int(x)), str(int(y)), str(int(duration_ms))],
                       check=True, capture_output=True, timeout=self.timeout)
