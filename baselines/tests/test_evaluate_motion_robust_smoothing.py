from __future__ import annotations

import unittest

import numpy as np

from scripts.evaluate_motion_robust_smoothing import (
    build_candidate,
    robustify_motion_by_group,
)


class MotionRobustEvaluationTests(unittest.TestCase):
    def test_group_filter_does_not_cross_sequence_boundary(self) -> None:
        motion = np.zeros((10, 3), dtype=np.float64)
        motion[:5, 0] = 1.0
        motion[5:, 0] = 100.0
        groups = np.asarray([0] * 5 + [1] * 5)

        result = robustify_motion_by_group(motion, groups, median_window=5)

        np.testing.assert_allclose(result[:5, 0], 1.0)
        np.testing.assert_allclose(result[5:, 0], 100.0)

    def test_candidate_has_expected_shape_and_finite_values(self) -> None:
        model = np.arange(60, dtype=np.float64).reshape(20, 3) / 10.0
        motion = model.copy()
        motion[4, 0] = 100.0
        physical_vz = model[:, 2] + 1.0
        quality = np.linspace(0.0, 1.0, 20)
        groups = np.asarray([0] * 10 + [1] * 10)

        result = build_candidate(
            model,
            motion,
            physical_vz,
            quality,
            groups,
            motion_median_window=3,
            post_smooth_window=5,
        )

        self.assertEqual(result.shape, model.shape)
        self.assertTrue(np.all(np.isfinite(result)))


if __name__ == "__main__":
    unittest.main()
