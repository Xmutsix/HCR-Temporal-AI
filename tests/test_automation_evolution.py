import unittest

import numpy as np

from hcr_ai.evolution import EvolutionConfig, EvolutionEngine
from hcr_ai.session import (
    GameSessionManager, Screen, ScreenObservation, SessionPhase
)


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class FakeRecognizer:
    def __init__(self, screen):
        self.screen = screen

    def classify(self, frame):
        return ScreenObservation(self.screen, self.screen.value, 120, 4)


class SessionTests(unittest.TestCase):
    def test_start_requires_stable_garage_and_waits_one_second(self):
        clock = FakeClock()
        recognizer = FakeRecognizer(Screen.GARAGE)
        manager = GameSessionManager({
            "stable_frames": 2, "ocr_interval_sec": 0.1,
            "garage_settle_sec": 0.0, "tap_cooldown_sec": 0.0,
            "agent_start_delay_sec": 1.0,
        }, recognizer, clock)
        self.assertEqual(manager.observe(None).action, "wait")
        clock.advance(0.11)
        self.assertEqual(manager.observe(None).action, "tap_start")
        recognizer.screen = Screen.RUNNING
        clock.advance(0.11)
        manager.observe(None)
        clock.advance(0.11)
        result = manager.observe(None)
        self.assertEqual(result.phase, SessionPhase.RUNNING)
        self.assertEqual(result.action, "neutral")
        clock.advance(1.01)
        self.assertEqual(manager.observe(None).action, "drive")

    def test_unknown_screen_never_taps(self):
        clock = FakeClock()
        manager = GameSessionManager(
            {"stable_frames": 1, "ocr_interval_sec": 0.01},
            FakeRecognizer(Screen.UNKNOWN), clock
        )
        for _ in range(5):
            self.assertNotIn(manager.observe(None).action, ("tap_start", "tap_repeat"))
            clock.advance(1.0)

    def test_crash_waits_for_results_without_revive_tap(self):
        clock = FakeClock()
        recognizer = FakeRecognizer(Screen.GARAGE)
        manager = GameSessionManager({
            "stable_frames": 1, "garage_settle_sec": 0.0,
            "tap_cooldown_sec": 0.0, "ocr_interval_sec": 0.01,
        }, recognizer, clock)
        self.assertEqual(manager.observe(None).action, "tap_start")
        recognizer.screen = Screen.RUNNING
        clock.advance(0.02)
        manager.observe(None)
        recognizer.screen = Screen.CRASHED
        clock.advance(0.02)
        command = manager.observe(None)
        self.assertEqual(command.phase, SessionPhase.WAIT_RESULTS)
        self.assertEqual(command.action, "neutral")
        clock.advance(1.0)
        self.assertEqual(manager.observe(None).action, "neutral")


class EvolutionTests(unittest.TestCase):
    def test_selection_keeps_best_and_mutates_population(self):
        engine = EvolutionEngine(
            16, EvolutionConfig(population_size=4, elite_count=1, seed=7)
        )
        original_best = engine.population[2].copy()
        for i, score in enumerate([10, 20, 100, 30]):
            engine.record_result(i, score, 0, False, True)
        order = engine.next_generation()
        self.assertEqual(order[0], 2)
        np.testing.assert_array_equal(engine.population[0], original_best)
        self.assertEqual(engine.generation, 1)
        self.assertTrue(np.isnan(engine.fitness).all())

    def test_requires_all_agents_to_finish(self):
        engine = EvolutionEngine(
            4, EvolutionConfig(population_size=3, elite_count=1)
        )
        with self.assertRaises(RuntimeError):
            engine.next_generation()


if __name__ == "__main__":
    unittest.main()
