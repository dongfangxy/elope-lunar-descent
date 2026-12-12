from __future__ import annotations

import unittest

import numpy as np

from scripts.blend_motion_physics_robust import (
    fuse_sequence_arrays,
    robustify_motion,
)


class RobustMotionBlendTests(unittest.TestCase):
    def test_robustify_motion_is_axis_isolated(self) -> None:
        motion = np.zeros((7, 3), dtype=np.float64)
        motion[3, 0] = 100.0
        motion[:, 1] = np.arange(7, dtype=np.float64)

        result = robustify_motion(motion, median_window=3)

        self.assertEqual(result[3, 0], 0.0)
        np.testing.assert_allclose(result[:, 1], motion[:, 1])
        np.testing.assert_allclose(result[:, 2], motion[:, 2])

    def test_robustify_motion_returns_copy_when_disabled(self) -> None:
        motion = np.arange(18, dtype=np.float64).reshape(6, 3)
        result = robustify_motion(motion, median_window=1)

        np.testing.assert_array_equal(result, motion)
        self.assertIsNot(result, motion)

    def test_fuse_sequence_arrays_matches_formula(self) -> None:
        model = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        motion = np.asarray([[11.0, 12.0, 30.0], [14.0, 15.0, 60.0]])
        physical_vz = np.asarray([13.0, 16.0])
        weights = np.asarray([0.0, 0.25])

        result = fuse_sequence_arrays(
            model, motion, physical_vz, weights, weight_vz=0.5
        )

        expected = np.asarray([[1.0, 2.0, 8.0], [6.5, 7.5, 11.0]])
        np.testing.assert_allclose(result, expected)

    def test_invalid_windows_are_rejected(self) -> None:
        motion = np.zeros((5, 3), dtype=np.float64)
        for window in (0, 2, 4):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    robustify_motion(motion, median_window=window)


if __name__ == "__main__":
    unittest.main()
