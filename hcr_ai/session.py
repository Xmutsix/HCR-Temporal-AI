"""Fail-closed visual state machine for fully automated HCR2 race sessions.

OCR is deliberately optional at import time. Auto mode refuses to press UI
controls when the screen cannot be classified with sufficient confidence.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2


class Screen(str, Enum):
    UNKNOWN = "unknown"
    GARAGE = "garage"
    RUNNING = "running"
    CRASHED = "crashed"
    OUT_OF_FUEL = "out_of_fuel"
    RESULTS = "results"


class SessionPhase(str, Enum):
    WAITING = "waiting"
    STARTING = "starting"
    RUNNING = "running"
    WAIT_RESULTS = "wait_results"
    RESULTS = "results"
    RESTARTING = "restarting"
    PAUSED = "paused"


@dataclass
class ScreenObservation:
    screen: Screen
    text: str
    distance_m: Optional[int] = None
    coins: Optional[int] = None


@dataclass
class SessionCommand:
    phase: SessionPhase
    action: str = "wait"  # wait | tap_start | tap_repeat | drive | neutral | episode_done
    observation: Optional[ScreenObservation] = None
    reason: str = ""


class GameScreenRecognizer:
    """OCR-based screen recognizer. Requires the Tesseract binary + pytesseract."""

    def __init__(self, config: dict):
        self.config = config
        self._ocr = None
        self._last_text = ""
        self._last_at = 0.0

    def _read_text(self, frame):
        try:
            import pytesseract
        except ImportError as exc:
            raise RuntimeError(
                "Auto mode needs pytesseract. Install it with "
                "'python -m pip install pytesseract' and install the Tesseract "
                "OCR Windows binary; see AUTO_MODE.md."
            ) from exc
        exe = self.config.get("tesseract_cmd")
        if exe:
            pytesseract.pytesseract.tesseract_cmd = exe
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Upscale to help OCR on the relatively small mobile HUD text.
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        return pytesseract.image_to_string(
            gray, lang=self.config.get("languages", "rus+eng"),
            config="--psm 11"
        ).upper().replace("Ё", "Е")

    @staticmethod
    def _number(pattern, text):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            return None
        try:
            return int(match.group(1).replace(" ", "").replace(".", "").replace(",", ""))
        except (ValueError, AttributeError):
            return None

    def classify(self, frame) -> ScreenObservation:
        text = self._read_text(frame)
        compact = re.sub(r"\s+", " ", text)
        # Terminal strings have priority over generic result/gameplay detection.
        if ("ВОДИТЕЛЬ РАЗБИЛСЯ" in compact or "DRIVER DOWN" in compact
                or "DRIVER CRASHED" in compact):
            screen = Screen.CRASHED
        elif ("КОНЧИЛОСЬ ТОПЛИВО" in compact or "OUT OF FUEL" in compact
              or "NO FUEL" in compact):
            screen = Screen.OUT_OF_FUEL
        elif ("РАССТОЯНИЕ" in compact and ("ПОВТОР" in compact or "ДАЛЕЕ" in compact)):
            screen = Screen.RESULTS
        elif ("СТАРТ" in compact and ("HILL CLIMBER" in compact or "АВТОМОБИЛИ" in compact)):
            screen = Screen.GARAGE
        else:
            # A running game normally exposes the distance HUD. Do not infer
            # gameplay merely from a colourful frame or absence of menu text.
            distance = self._number(r"(\d[\d\s.,]*)\s*M\b", compact)
            if distance is not None and not any(
                marker in compact for marker in ("СТАРТ", "ПОВТОР", "РАЗБИЛСЯ")
            ):
                screen = Screen.RUNNING
            else:
                screen = Screen.UNKNOWN

        distance = self._number(r"(?:РАССТОЯНИЕ\s*)?(\d[\d\s.,]*)\s*M\b", compact)
        coins = self._number(r"(?:СОБРАНО\s*:?\s*)(\d[\d\s.,]*)", compact)
        return ScreenObservation(screen, compact, distance, coins)


class GameSessionManager:
    """Orchestrates one race at a time; it never taps an unrecognised screen."""

    def __init__(self, config: dict, recognizer=None, clock=time.monotonic):
        self.config = config
        self.recognizer = recognizer or GameScreenRecognizer(config)
        self.clock = clock
        self.phase = SessionPhase.WAITING
        self._candidate = Screen.UNKNOWN
        self._candidate_count = 0
        self._last_ocr_at = 0.0
        self._last_tap_at = -1e9
        self._stable_screen = Screen.UNKNOWN
        self._new_observation = False
        self._phase_at = self.clock()
        self._start_attempts = 0
        self._episode = 0
        self._last_observation = None
        self._start_after = 0.0

    def _stable(self, observation):
        required = max(1, int(self.config.get("stable_frames", 2)))
        if observation.screen == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = observation.screen
            self._candidate_count = 1
        return self._candidate_count >= required

    def _command(self, action, observation, reason=""):
        return SessionCommand(self.phase, action, observation, reason)

    def observe(self, frame) -> SessionCommand:
        now = self.clock()
        interval = float(self.config.get("ocr_interval_sec", 0.5))
        self._new_observation = (self._last_observation is None
                                 or now - self._last_ocr_at >= interval)
        if self._new_observation:
            observation = self.recognizer.classify(frame)
            self._last_observation = observation
            self._last_ocr_at = now
            if self._stable(observation):
                self._stable_screen = observation.screen
        else:
            observation = self._last_observation
        stable = self._stable_screen == observation.screen
        if not stable:
            return self._command("neutral" if self.phase in (
                SessionPhase.STARTING, SessionPhase.WAIT_RESULTS,
                SessionPhase.RESTARTING
            ) else "wait", observation, "waiting for stable screen classification")

        cooldown = float(self.config.get("tap_cooldown_sec", 2.0))
        if self.phase in (SessionPhase.WAITING, SessionPhase.RESTARTING):
            if observation.screen == Screen.GARAGE:
                if now - self._phase_at >= float(self.config.get("garage_settle_sec", 0.5)):
                    if now - self._last_tap_at >= cooldown:
                        self.phase = SessionPhase.STARTING
                        self._phase_at = now
                        self._start_attempts += 1
                        self._last_tap_at = now
                        return self._command("tap_start", observation, "garage confirmed")
            elif observation.screen in (Screen.RUNNING, Screen.CRASHED, Screen.OUT_OF_FUEL, Screen.RESULTS):
                return self._command("neutral", observation, "unexpected screen; refusing UI input")
            return self._command("wait", observation, "waiting for garage")

        if self.phase == SessionPhase.STARTING:
            if observation.screen == Screen.RUNNING:
                self.phase = SessionPhase.RUNNING
                self._phase_at = now
                self._start_after = now + float(self.config.get("agent_start_delay_sec", 1.0))
                self._episode += 1
                return self._command("neutral", observation, "race started; one-second warmup")
            if observation.screen in (Screen.CRASHED, Screen.OUT_OF_FUEL, Screen.RESULTS):
                self.phase = SessionPhase.WAIT_RESULTS
                self._phase_at = now
                return self._command("neutral", observation, "terminal screen detected during start")
            if now - self._phase_at > float(self.config.get("transition_timeout_sec", 15.0)):
                self.phase = SessionPhase.PAUSED
                return self._command("neutral", observation, "start transition timed out; manual inspection required")
            return self._command("neutral", observation, "waiting for gameplay")

        if self.phase == SessionPhase.RUNNING:
            if observation.screen in (Screen.CRASHED, Screen.OUT_OF_FUEL):
                self.phase = SessionPhase.WAIT_RESULTS
                self._phase_at = now
                return self._command("neutral", observation, observation.screen.value)
            if observation.screen == Screen.RESULTS:
                self.phase = SessionPhase.RESULTS
                self._phase_at = now
                return self._command("episode_done", observation, "results screen detected")
            if observation.screen == Screen.RUNNING:
                if now < self._start_after:
                    return self._command("neutral", observation, "one-second start delay")
                return self._command("drive", observation, "gameplay confirmed")
            return self._command("neutral", observation, "screen uncertain; fail-safe neutral")

        if self.phase == SessionPhase.WAIT_RESULTS:
            if observation.screen == Screen.RESULTS:
                self.phase = SessionPhase.RESULTS
                self._phase_at = now
                return self._command("episode_done", observation, "results screen detected")
            if now - self._phase_at > float(self.config.get("results_timeout_sec", 45.0)):
                self.phase = SessionPhase.PAUSED
                return self._command("neutral", observation, "results screen timeout; no blind taps")
            return self._command("neutral", observation, "waiting for results; never buy revive")

        if self.phase == SessionPhase.RESULTS:
            if observation.screen == Screen.GARAGE:
                self.phase = SessionPhase.WAITING
                self._phase_at = now
                self._start_attempts = 0
                return self._command("wait", observation, "returned to garage")
            if now - self._phase_at >= float(self.config.get("results_settle_sec", 1.0)):
                if observation.screen == Screen.RESULTS:
                    self.phase = SessionPhase.RESTARTING
                    self._phase_at = now
                    self._last_tap_at = now
                    return self._command("tap_repeat", observation, "results confirmed")
            return self._command("wait", observation, "waiting before repeat")

        if self.phase == SessionPhase.PAUSED:
            return self._command("neutral", observation, "automation paused; manual intervention required")

        return self._command("neutral", observation, "unknown session state")

    def resume(self):
        self.phase = SessionPhase.WAITING
        self._phase_at = self.clock()
        self._candidate = Screen.UNKNOWN
        self._candidate_count = 0
        self._last_observation = None
        self._last_ocr_at = 0.0
        self._stable_screen = Screen.UNKNOWN
        self._last_tap_at = -1e9
        self._start_attempts = 0
