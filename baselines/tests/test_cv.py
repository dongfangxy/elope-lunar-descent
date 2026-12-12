from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.validation.cv import group_cv_eval


class _ZeroRegressor:
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg

    def fit(self, x: np.ndarray, y: np.ndarray) -> '_ZeroRegressor':
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.zeros((x.shape[0], 3), dtype=np.float64)


class GroupCvValidationTest(unittest.TestCase):
    def test_valid_group_cv_builds_complete_oof(self) -> None:
        x = np.arange(8, dtype=np.float64).reshape(4, 2)
        y = np.zeros((4, 3), dtype=np.float64)
        altitude = np.ones(4, dtype=np.float64)
        groups = np.array([0, 0, 1, 1])

        with patch('src.validation.cv.BaselineRegressor', _ZeroRegressor):
            result = group_cv_eval(
                x,
                y,
                altitude,
                groups,
                n_splits=2,
                return_oof=True,
            )

        self.assertEqual(result['mean_score'], 0.0)
        self.assertEqual(result['mean_vector_rmse'], 0.0)
        self.assertEqual(len(result['fold_details']), 2)
        np.testing.assert_array_equal(result['oof_pred'], y)

    def test_n_splits_must_be_at_least_two(self) -> None:
        with self.assertRaisesRegex(ValueError, 'at least 2'):
            group_cv_eval(
                np.zeros((2, 1)),
                np.zeros((2, 3)),
                np.ones(2),
                np.array([0, 1]),
                n_splits=1,
            )

    def test_n_splits_cannot_exceed_unique_groups(self) -> None:
        with self.assertRaisesRegex(ValueError, 'unique groups'):
            group_cv_eval(
                np.zeros((4, 1)),
                np.zeros((4, 3)),
                np.ones(4),
                np.array([0, 0, 1, 1]),
                n_splits=3,
            )

    def test_sample_count_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, 'sample counts differ'):
            group_cv_eval(
                np.zeros((3, 1)),
                np.zeros((2, 3)),
                np.ones(3),
                np.array([0, 1, 2]),
                n_splits=2,
            )

    def test_non_finite_features_are_rejected(self) -> None:
        x = np.array([[0.0], [np.nan]])
        with self.assertRaisesRegex(ValueError, 'x contains non-finite'):
            group_cv_eval(
                x,
                np.zeros((2, 3)),
                np.ones(2),
                np.array([0, 1]),
                n_splits=2,
            )

    def test_target_shape_is_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, 'shape'):
            group_cv_eval(
                np.zeros((2, 1)),
                np.zeros((2, 2)),
                np.ones(2),
                np.array([0, 1]),
                n_splits=2,
            )


if __name__ == '__main__':
    unittest.main()
