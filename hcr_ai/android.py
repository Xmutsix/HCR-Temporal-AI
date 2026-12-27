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
        """Tap normalized coordinates, converting stream pixels to device pixels.

        scrcpy may downscale the video (for example 1280x590) while Android input
        expects the phone's full logical display coordinates. Use wm size and
        the observed frame aspect ratio to account for scaling and rotation.
        """
        if not (0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0):
            raise ValueError("normalized tap coordinates must be within [0, 1]")
        fw, fh = int(width), int(height)
        if fw <= 0 or fh <= 0:
            raise ValueError("frame dimensions must be positive")
        dw, dh = fw, fh
        try:
            output = self.shell("wm", "size")
            import re
            sizes = re.findall(r"(?:Physical|Override) size:\\s*(\\d+)x(\\d+)", output)
            if sizes:
                dw, dh = map(int, sizes[-1])
                # wm size can report the natural portrait orientation. Match
                # the current stream orientation before mapping touch points.
                if (dw > dh) != (fw > fh):
                    dw, dh = dh, dw
        except Exception:
            # Fallback is the stream's own dimensions; calibration may be off
            # on downscaled streams, but the operation remains bounded.
            dw, dh = fw, fh
        self.tap(round(float(x) * (dw - 1)),
                 round(float(y) * (dh - 1)))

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
