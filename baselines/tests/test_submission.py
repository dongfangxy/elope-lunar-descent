from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.validation.submission import (
    blend_submissions,
    expected_submission_lengths,
    validate_submission,
)


def _submission(value: float = 0.0) -> dict:
    return {
        "28": {
            "vx": [value, value + 1.0],
            "vy": [value + 2.0, value + 3.0],
            "vz": [value + 4.0, value + 5.0],
        }
    }


class SubmissionValidationTest(unittest.TestCase):
    def test_valid_submission_returns_sequence_lengths(self) -> None:
        lengths = validate_submission(_submission(), expected_lengths={"28": 2})
        self.assertEqual(lengths, {"28": 2})

    def test_missing_sequence_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_submission(_submission(), expected_lengths={"28": 2, "29": 2})

    def test_axis_length_mismatch_is_rejected(self) -> None:
        submission = _submission()
        submission["28"]["vz"] = [1.0]
        with self.assertRaisesRegex(ValueError, "axis lengths differ"):
            validate_submission(submission)

    def test_non_finite_value_is_rejected(self) -> None:
        submission = _submission()
        submission["28"]["vx"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_submission(submission)

    def test_expected_timestamp_count_is_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp count mismatch"):
            validate_submission(_submission(), expected_lengths={"28": 3})

    def test_blend_is_weighted_and_validated(self) -> None:
        merged = blend_submissions(_submission(0.0), _submission(10.0), weight_a=0.25)
        np.testing.assert_allclose(merged["28"]["vx"], [7.5, 8.5])
        self.assertEqual(validate_submission(merged), {"28": 2})

    def test_blend_rejects_invalid_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, "weight_a"):
            blend_submissions(_submission(), _submission(), weight_a=1.5)

    def test_blend_rejects_length_mismatch(self) -> None:
        submission_b = _submission()
        for axis in ("vx", "vy", "vz"):
            submission_b["28"][axis].append(1.0)
        with self.assertRaisesRegex(ValueError, "lengths mismatch"):
            blend_submissions(_submission(), submission_b, weight_a=0.5)

    def test_expected_lengths_reads_only_timestamp_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_dir = Path(tmp_dir)
            np.savez(test_dir / "0028.npz", timestamps=np.array([0.0, 1.0]))
            np.savez(test_dir / "0029.npz", timestamps=np.array([0.0, 1.0, 2.0]))

            lengths = expected_submission_lengths(test_dir)

        self.assertEqual(lengths, {"28": 2, "29": 3})


if __name__ == "__main__":
    unittest.main()
