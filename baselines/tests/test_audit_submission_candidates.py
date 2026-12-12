from __future__ import annotations

import unittest

import numpy as np

from scripts.audit_submission_candidates import (
    candidate_diagnostics,
    difference_diagnostics,
)


def _submission(offset: float = 0.0) -> dict:
    return {
        "28": {
            "vx": [offset, offset + 1.0, offset + 2.0],
            "vy": [0.0, 0.0, 0.0],
            "vz": [0.0, 0.0, 0.0],
        },
        "29": {
            "vx": [10.0, 10.0, 10.0],
            "vy": [offset, offset + 2.0, offset + 4.0],
            "vz": [0.0, 0.0, 0.0],
        },
    }


class AuditSubmissionCandidatesTest(unittest.TestCase):
    def test_candidate_diagnostics_do_not_cross_sequence_boundaries(self) -> None:
        diagnostics = candidate_diagnostics(_submission())

        self.assertEqual(diagnostics["sequence_count"], 2)
        self.assertEqual(diagnostics["timestamp_count"], 6)
        self.assertAlmostEqual(diagnostics["jump_max"], 2.0)

    def test_difference_diagnostics_match_constant_axis_shift(self) -> None:
        reference = _submission(0.0)
        candidate = _submission(1.0)

        diagnostics = difference_diagnostics(reference, candidate)

        self.assertAlmostEqual(diagnostics["max_absolute_difference"], 1.0)
        self.assertAlmostEqual(
            diagnostics["axis_rmse"]["vx"], np.sqrt(0.5), places=12
        )
        self.assertAlmostEqual(
            diagnostics["axis_rmse"]["vy"], np.sqrt(0.5), places=12
        )
        self.assertAlmostEqual(diagnostics["axis_rmse"]["vz"], 0.0)


if __name__ == "__main__":
    unittest.main()
