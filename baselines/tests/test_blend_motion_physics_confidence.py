from __future__ import annotations

import unittest

import numpy as np

from scripts.blend_motion_physics_confidence import (
    motion_confidence_gate,
    smooth_velocity_per_axis,
)


class ConfidenceMotionBlendTests(unittest.TestCase):
    def test_constant_motion_has_full_confidence(self) -> None:
        motion = np.full((21, 3), 4.0, dtype=np.float64)

        center, dispersion, gate = motion_confidence_gate(motion)

        np.testing.assert_array_equal(center, motion)
        np.testing.assert_array_equal(dispersion, np.zeros(21))
        np.testing.assert_array_equal(gate, np.ones(21))

    def test_unstable_horizontal_motion_reduces_confidence(self) -> None:
        rng = np.random.default_rng(42)
        motion = np.zeros((41, 3), dtype=np.float64)
        motion[:, :2] = rng.normal(0.0, 80.0, size=(41, 2))

        _, dispersion, gate = motion_confidence_gate(
            motion, median_window=17, tau=20.0, minimum=0.25
        )

        self.assertGreater(float(dispersion.max()), 0.0)
        self.assertLess(float(gate.min()), 0.3)
        self.assertTrue(np.all((gate >= 0.25) & (gate <= 1.0)))

    def test_vertical_instability_does_not_change_horizontal_gate(self) -> None:
        motion = np.zeros((21, 3), dtype=np.float64)
        motion[5:16:2, 2] = 100.0

        _, dispersion, gate = motion_confidence_gate(motion)

        np.testing.assert_array_equal(dispersion, np.zeros(21))
        np.testing.assert_array_equal(gate, np.ones(21))

    def test_per_axis_smoothing_preserves_shape_and_finite_values(self) -> None:
        time = np.linspace(0.0, 1.0, 51)
        values = np.column_stack(
            [time + np.sin(30.0 * time), time, time**2]
        )

        result = smooth_velocity_per_axis(values, 31, 37)

        self.assertEqual(result.shape, values.shape)
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertLess(np.std(np.diff(result[:, 0])), np.std(np.diff(values[:, 0])))

    def test_invalid_gate_parameters_are_rejected(self) -> None:
        motion = np.zeros((21, 3), dtype=np.float64)
        for tau in (0.0, -1.0, float("nan")):
            with self.subTest(tau=tau):
                with self.assertRaises(ValueError):
                    motion_confidence_gate(motion, tau=tau)


if __name__ == "__main__":
    unittest.main()
