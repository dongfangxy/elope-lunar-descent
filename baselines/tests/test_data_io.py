from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.data.io import SequenceData, load_sequence, validate_sequence


class DataIoTest(unittest.TestCase):
    def test_load_sequence_disables_pickle_and_preserves_compact_event_dtypes(self) -> None:
        event_dtype = np.dtype(
            [("x", np.uint16), ("y", np.uint16), ("p", np.int8), ("t", np.int64)]
        )
        events = np.array([(1, 2, 1, 500_000), (3, 4, 0, 1_000_000)], dtype=event_dtype)
        timestamps = np.array([0.5, 1.0])
        traj = np.zeros((2, 12), dtype=np.float64)
        range_meter = np.array([[0.0, 100.0], [1.0, 90.0]])

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "0042.npz"
            np.savez(
                path,
                events=events,
                timestamps=timestamps,
                traj=traj,
                range_meter=range_meter,
            )
            sequence = load_sequence(path)

        self.assertEqual(sequence.sequence_id, "0042")
        self.assertEqual(sequence.events_x.dtype, np.dtype(np.uint16))
        self.assertEqual(sequence.events_y.dtype, np.dtype(np.uint16))
        self.assertEqual(sequence.events_p.dtype, np.dtype(np.int8))
        self.assertEqual(sequence.events_t_sec.dtype, np.dtype(np.float64))
        np.testing.assert_allclose(sequence.events_t_sec, [0.5, 1.0])
        self.assertTrue(validate_sequence(sequence)["ok"])

    def test_object_event_array_is_rejected_without_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "object_events.npz"
            np.savez(
                path,
                events=np.array([{"x": 1}], dtype=object),
                timestamps=np.array([0.0]),
                traj=np.zeros((1, 12)),
                range_meter=np.array([[0.0, 1.0]]),
            )
            with self.assertRaisesRegex(ValueError, "Object arrays"):
                load_sequence(path)

    def test_validate_sequence_handles_scalar_event_array(self) -> None:
        sequence = SequenceData(
            sequence_id="scalar",
            events_x=np.array(1.0),
            events_y=np.array([1.0]),
            events_p=np.array([1.0]),
            events_t_sec=np.array([0.0]),
            timestamps_sec=np.array([0.0]),
            traj=np.zeros((1, 12)),
            range_meter=np.array([[0.0, 1.0]]),
        )

        result = validate_sequence(sequence)

        self.assertFalse(result["ok"])
        self.assertTrue(any("events_x shape invalid" in issue for issue in result["issues"]))

    def test_validate_sequence_reports_length_and_input_column_errors(self) -> None:
        sequence = SequenceData(
            sequence_id="bad",
            events_x=np.array([1.0, 2.0]),
            events_y=np.array([1.0]),
            events_p=np.array([1.0, 0.0]),
            events_t_sec=np.array([1.0, 0.5]),
            timestamps_sec=np.array([0.0, 1.0]),
            traj=np.zeros((1, 12)),
            range_meter=np.array([[1.0, 1.0], [0.0, 2.0]]),
        )
        sequence.traj[:, 6] = np.nan

        result = validate_sequence(sequence)

        self.assertFalse(result["ok"])
        self.assertTrue(any("event array lengths differ" in issue for issue in result["issues"]))
        self.assertTrue(any("events time" in issue for issue in result["issues"]))
        self.assertTrue(any("row counts differ" in issue for issue in result["issues"]))
        self.assertTrue(any("input columns" in issue for issue in result["issues"]))
        self.assertTrue(any("range meter time" in issue for issue in result["issues"]))


if __name__ == "__main__":
    unittest.main()
