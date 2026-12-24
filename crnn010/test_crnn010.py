"""Fast checks, no dataset or TensorFlow needed: python -m unittest test_crnn010"""

import unittest

import numpy as np

import features as F
from build_manifest import leaks
from live_mic import Stream
from signal_chain import n_wave
from train import rate_ci, threshold_at_far, window_at


class LoudDetector:
    """Stands in for a model: fires when a window contains a loud sample."""
    name = "fake"

    def score(self, windows):
        return (np.abs(windows).max(axis=1) > 0.5).astype(np.float32)


class Features(unittest.TestCase):
    def test_shapes_and_silence(self):
        for y in (np.zeros(F.WIN), np.random.default_rng(0).normal(size=F.WIN), np.ones(10)):
            p, d = F.extract(y.astype(np.float32))
            self.assertEqual((p.shape, d.shape), ((F.N_MELS, F.N_FRAMES), (F.N_DESC,)))
            self.assertTrue(np.isfinite(p).all() and np.isfinite(d).all())

    def test_gain_and_dc_do_not_matter(self):
        y = np.random.default_rng(1).normal(size=F.WIN).astype(np.float32)
        for a, b in zip(F.extract(y), F.extract(0.01 * y + 0.2)):
            np.testing.assert_allclose(a, b, atol=2e-2)

    def test_sliding_windows_cover_the_end(self):
        y = np.arange(F.WIN + F.HOP + 100, dtype=np.float32)
        w = F.sliding_windows(y)
        self.assertEqual(w[-1][-1], y[-1])
        self.assertEqual(len(F.sliding_windows(y[:50])), 1)

    def test_training_window_contains_the_shot(self):
        rng = np.random.default_rng(2)
        for center in (0, 5000, 39999):
            y = np.zeros(40000, np.float32)
            y[center] = 1
            for _ in range(20):
                self.assertEqual(window_at(y, center, rng).max(), 1)


class Metrics(unittest.TestCase):
    def test_threshold_respects_the_target(self):
        neg = np.random.default_rng(3).random(400).astype(np.float32)
        self.assertEqual(int((neg >= np.float32(threshold_at_far(neg, 0.01))).sum()), 4)

    def test_interval_resamples_sources(self):
        hit = np.repeat([True, False], 50)
        one_source_each = rate_ci(hit, np.arange(100))["ci95"]
        two_sources = rate_ci(hit, np.repeat([0, 1], 50))["ci95"]
        self.assertLess(np.ptp(one_source_each), np.ptp(two_sources))

    def test_leaks(self):
        rows = [dict(source_id="a", split="train"), dict(source_id="a", split="test")]
        self.assertEqual(leaks(rows), ["a"])
        self.assertEqual(leaks(rows[:1]), [])


class Live(unittest.TestCase):
    def events(self, y, **kw):
        s = Stream(LoudDetector(), 0.5, **kw)
        return sum(s.push(y[i:i + F.HOP])["event"] for i in range(0, len(y) - F.HOP + 1, F.HOP))

    def test_one_shot_is_one_event(self):
        y = np.zeros(5 * F.SR, np.float32)
        y[2 * F.SR] = 0.9
        self.assertEqual(self.events(y), 1)

    def test_separate_shots_are_separate_events(self):
        y = np.zeros(12 * F.SR, np.float32)
        y[[2 * F.SR, 8 * F.SR]] = 0.9
        self.assertEqual(self.events(y), 2)

    def test_quiet_audio_is_ignored(self):
        self.assertEqual(self.events(np.full(5 * F.SR, 0.6, np.float32), min_dbfs=0.0), 0)


class Physics(unittest.TestCase):
    def test_n_wave_falls_linearly_from_plus_to_minus(self):
        p = n_wave(np.linspace(0, 1e-3, 101), 1.0, 1e-3)
        np.testing.assert_allclose(p, np.linspace(1, -1, 101), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
