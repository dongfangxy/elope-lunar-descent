from __future__ import annotations

import unittest

import numpy as np

from src.validation.metrics import (
    normalized_velocity_score,
    sequence_normalized_velocity_error,
    velocity_vector_rmse,
)


class VelocityMetricsTest(unittest.TestCase):
    def test_zero_error_scores_zero(self) -> None:
        y_true = np.zeros((2, 3), dtype=np.float64)
        altitude = np.array([-10.0, -20.0])
        groups = np.array([0, 0])

        self.assertEqual(velocity_vector_rmse(y_true, y_true), 0.0)
        self.assertEqual(
            sequence_normalized_velocity_error(y_true, y_true, altitude), 0.0
        )
        self.assertEqual(
            normalized_velocity_score(y_true, y_true, altitude, groups), 0.0
        )

    def test_single_sequence_matches_hand_calculation(self) -> None:
        y_true = np.zeros((2, 3), dtype=np.float64)
        y_pred = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 10.0]])
        altitude = np.array([-10.0, -20.0])

        score = sequence_normalized_velocity_error(y_true, y_pred, altitude)

        self.assertAlmostEqual(score, 0.5)

    def test_sequences_have_equal_weight(self) -> None:
        y_true = np.zeros((4, 3), dtype=np.float64)
        y_pred = np.array(
            [
                [10.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        )
        altitude = np.full(4, -10.0)
        groups = np.array([0, 1, 1, 1])

        score = normalized_velocity_score(y_true, y_pred, altitude, groups)

        self.assertAlmostEqual(score, 0.5)
        self.assertNotAlmostEqual(score, 0.25)

    def test_positive_and_negative_altitude_are_equivalent(self) -> None:
        y_true = np.zeros((2, 3), dtype=np.float64)
        y_pred = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 10.0]])
        altitude = np.array([10.0, 20.0])

        positive = sequence_normalized_velocity_error(y_true, y_pred, altitude)
        negative = sequence_normalized_velocity_error(y_true, y_pred, -altitude)

        self.assertAlmostEqual(positive, negative)

    def test_zero_altitude_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "altitude"):
            sequence_normalized_velocity_error(
                np.zeros((1, 3)), np.zeros((1, 3)), np.array([0.0])
            )

    def test_non_finite_values_are_rejected(self) -> None:
        y_true = np.zeros((1, 3), dtype=np.float64)
        y_pred = np.array([[np.nan, 0.0, 0.0]])

        with self.assertRaisesRegex(ValueError, "non-finite"):
            velocity_vector_rmse(y_true, y_pred)

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            velocity_vector_rmse(np.zeros((1, 3)), np.zeros((1, 2)))

    def test_group_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "groups"):
            normalized_velocity_score(
                np.zeros((2, 3)),
                np.zeros((2, 3)),
                np.ones(2),
                np.array([0]),
            )


if __name__ == "__main__":
    unittest.main()
