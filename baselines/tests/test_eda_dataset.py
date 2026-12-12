from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.eda_dataset import build_report


class EdaDatasetTest(unittest.TestCase):
    def test_build_report_summarizes_files_without_retaining_sequences(self) -> None:
        event_dtype = np.dtype(
            [("x", np.uint8), ("y", np.uint8), ("p", np.bool_), ("t", np.int64)]
        )
        events = np.array([(1, 2, True, 0), (3, 4, False, 1_000_000)], dtype=event_dtype)
        timestamps = np.array([0.0, 1.0])
        traj = np.zeros((2, 12), dtype=np.float64)
        range_meter = np.array([[0.0, 100.0], [1.0, 90.0]])

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_root = Path(tmp_dir)
            for split, sequence_id in (("train", "0000"), ("test", "0028")):
                split_dir = dataset_root / split
                split_dir.mkdir(parents=True)
                np.savez(
                    split_dir / f"{sequence_id}.npz",
                    events=events,
                    timestamps=timestamps,
                    traj=traj,
                    range_meter=range_meter,
                )

            report = build_report(dataset_root)

        self.assertEqual(report["splits"]["train"]["count"], 1)
        self.assertEqual(report["splits"]["test"]["count"], 1)
        self.assertEqual(report["splits"]["train"]["events_min"], 2)
        self.assertEqual(report["splits"]["test"]["timestamps_len_unique"], [2])
        self.assertTrue(report["files"]["train"][0]["ok"])
        self.assertTrue(report["files"]["test"][0]["ok"])


if __name__ == "__main__":
    unittest.main()
