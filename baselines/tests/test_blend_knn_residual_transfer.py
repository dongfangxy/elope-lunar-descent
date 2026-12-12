from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from scripts.blend_knn_residual_transfer import (
    apply_residual_transfer,
    distance_gate,
    standardized_distances,
    visible_sequence_descriptor,
)
from src.data.io import SequenceData


def _sequence(hidden_offset: float = 0.0) -> SequenceData:
    timestamps = np.linspace(0.0, 11.9, 120)
    events_t = np.linspace(0.0, 12.0, 2400, endpoint=False)
    traj = np.zeros((120, 12), dtype=np.float64)
    traj[:, :6] = hidden_offset
    traj[:, 6] = np.linspace(0.0, 0.2, 120)
    traj[:, 7] = np.linspace(-0.1, 0.1, 120)
    traj[:, 8] = np.linspace(0.05, -0.05, 120)
    traj[:, 9:12] = 0.01
    return SequenceData(
        sequence_id="0",
        events_x=np.arange(2400, dtype=np.int64) % 200,
        events_y=(np.arange(2400, dtype=np.int64) * 3) % 200,
        events_p=np.ones(2400, dtype=np.int8),
        events_t_sec=events_t,
        timestamps_sec=timestamps,
        traj=traj,
        range_meter=np.column_stack(
            [timestamps, np.linspace(3000.0, 200.0, 120)]
        ),
    )


class TestKnnResidualTransfer(unittest.TestCase):
    def test_descriptor_ignores_hidden_trajectory_columns(self) -> None:
        first = visible_sequence_descriptor(_sequence(hidden_offset=0.0))
        second = visible_sequence_descriptor(_sequence(hidden_offset=12345.0))
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(np.isfinite(first)))

    def test_standardized_distances_identify_exact_row(self) -> None:
        descriptors = np.asarray(
            [[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]], dtype=np.float64
        )
        distances = standardized_distances(descriptors, descriptors[1])
        self.assertEqual(int(np.argmin(distances)), 1)
        self.assertAlmostEqual(float(distances[1]), 0.0)

    def test_distance_gate_suppresses_out_of_library_sequence(self) -> None:
        self.assertAlmostEqual(distance_gate(0.5), 1.0)
        self.assertAlmostEqual(distance_gate(0.75), 1.0)
        self.assertLess(distance_gate(2.0), 0.01)
        with self.assertRaises(ValueError):
            distance_gate(-1.0)

    def test_apply_transfer_changes_only_horizontal_axes(self) -> None:
        submission = {
            "0": {
                "vx": [0.0] * 120,
                "vy": [1.0] * 120,
                "vz": [2.0] * 120,
            }
        }
        descriptor = visible_sequence_descriptor(_sequence())
        residual = np.zeros((1, 120, 3), dtype=np.float64)
        residual[0, :, 0] = 4.0
        residual[0, :, 1] = -2.0
        residual[0, :, 2] = 100.0
        library = {
            "sequence_ids": np.asarray([7], dtype=np.int64),
            "descriptors": descriptor[None, :],
            "residual_raw": residual.copy(),
            "residual_smooth": residual.copy(),
            "training_prediction": np.zeros((1, 120, 3), dtype=np.float64),
        }

        from unittest.mock import patch

        with patch(
            "scripts.blend_knn_residual_transfer.expected_submission_lengths",
            return_value={"0": 120},
        ), patch(
            "scripts.blend_knn_residual_transfer.load_sequence",
            return_value=_sequence(),
        ):
            output, diagnostics = apply_residual_transfer(
                submission,
                split_dir=Path("unused"),
                library=library,
                residual_scale=0.75,
            )

        np.testing.assert_allclose(output["0"]["vx"], 3.0)
        np.testing.assert_allclose(output["0"]["vy"], -0.5)
        np.testing.assert_allclose(output["0"]["vz"], 2.0)
        self.assertEqual(
            diagnostics["per_sequence"]["0"]["neighbor_sequence_id"], 7
        )


if __name__ == "__main__":
    unittest.main()
