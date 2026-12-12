from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

from scripts.post_smooth_submission import post_smooth_submission
from src.validation.submission import validate_submission


def _submission() -> dict:
    return {
        "28": {
            "vx": [0.0, 1.0, 8.0, 1.0, 0.0, -1.0, 0.0],
            "vy": [10.0] * 7,
            "vz": [-2.0] * 7,
        },
        "29": {
            "vx": [100.0] * 7,
            "vy": [50.0, 49.0, 42.0, 49.0, 50.0, 51.0, 50.0],
            "vz": [3.0] * 7,
        },
    }


class PostSmoothSubmissionTest(unittest.TestCase):
    def test_smooths_each_sequence_without_mutating_input(self) -> None:
        submission = _submission()
        original = deepcopy(submission)

        output, diagnostics = post_smooth_submission(submission, window=5)

        self.assertEqual(submission, original)
        self.assertEqual(validate_submission(output), {"28": 7, "29": 7})
        self.assertLess(output["28"]["vx"][2], submission["28"]["vx"][2])
        self.assertGreater(output["29"]["vy"][2], submission["29"]["vy"][2])
        np.testing.assert_allclose(output["28"]["vy"], [10.0] * 7)
        np.testing.assert_allclose(output["29"]["vx"], [100.0] * 7)
        self.assertEqual(set(diagnostics), {"28", "29"})

    def test_expected_lengths_are_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp count mismatch"):
            post_smooth_submission(
                _submission(), window=5, expected_lengths={"28": 7, "29": 8}
            )

    def test_optional_median_filter_rejects_spikes_per_sequence(self) -> None:
        output, _ = post_smooth_submission(
            _submission(), window=3, median_window=3
        )

        self.assertLess(output["28"]["vx"][2], 3.0)
        self.assertGreater(output["29"]["vy"][2], 47.0)
        np.testing.assert_allclose(output["28"]["vy"], [10.0] * 7)
        np.testing.assert_allclose(output["29"]["vx"], [100.0] * 7)

    def test_invalid_windows_are_rejected(self) -> None:
        for window in (0, 2, 4):
            with self.subTest(window=window):
                with self.assertRaisesRegex(ValueError, "odd integer"):
                    post_smooth_submission(_submission(), window=window)
        for median_window in (0, 2, 4):
            with self.subTest(median_window=median_window):
                with self.assertRaisesRegex(ValueError, "median_window"):
                    post_smooth_submission(
                        _submission(), window=5, median_window=median_window
                    )


if __name__ == "__main__":
    unittest.main()
