from __future__ import annotations

import unittest

import numpy as np

from src.models.smoothing import smooth_velocity_sequences


class SmoothingTest(unittest.TestCase):
    def test_window_zero_returns_copy(self) -> None:
        pred = np.random.default_rng(0).normal(size=(10, 3))
        out = smooth_velocity_sequences(pred, np.zeros(10, dtype=np.int64), window=0)
        self.assertTrue(np.array_equal(out, pred))
        self.assertIsNot(out, pred)

    def test_smooths_within_group_only(self) -> None:
        # two groups of 7 timestamps, deliberately noisy around a constant
        rng = np.random.default_rng(1)
        pred = np.vstack(
            [
                np.tile([10.0, -5.0, 2.0], (7, 1)) + rng.normal(0, 3, (7, 3)),
                np.tile([30.0, 5.0, -2.0], (7, 1)) + rng.normal(0, 3, (7, 3)),
            ]
        )
        groups = np.array([0] * 7 + [1] * 7)
        out = smooth_velocity_sequences(pred, groups, window=5)
        # smoothed values stay close to the group means and are continuous
        self.assertTrue(np.isfinite(out).all())
        # boundary between groups is not blended: group 1 stays near 30 on vx
        self.assertLess(abs(out[7, 0] - 30.0), 4.0)
        self.assertLess(abs(out[6, 0] - 10.0), 4.0)

    def test_short_group_is_left_untouched(self) -> None:
        pred = np.random.default_rng(2).normal(size=(2, 3))
        groups = np.array([0, 0])
        out = smooth_velocity_sequences(pred, groups, window=15)
        self.assertTrue(np.array_equal(out, pred))

    def test_negative_window_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "window"):
            smooth_velocity_sequences(
                np.zeros((3, 3)), np.zeros(3), window=-1
            )


if __name__ == "__main__":
    unittest.main()
