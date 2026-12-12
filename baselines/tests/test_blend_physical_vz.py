from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np

from src.data.io import SequenceData
from scripts.blend_physical_vz import blend_submission


def _write_synthetic_sequence(directory: Path) -> None:
    """Write a synthetic 3-timestamp sequence with a known range ramp."""
    timestamps = np.array([0.0, 1.0, 2.0])
    range_meter = np.array([[0.0, 100.0], [2.0, 40.0]])
    traj = np.zeros((3, 12), dtype=np.float64)
    traj[:, 6:9] = 0.0  # identity attitude -> body_z_global_z = 1
    traj[:, 9:12] = 0.0
    traj[:, :6] = np.nan  # masked target columns
    events = np.zeros(0, dtype=[("x", "u1"), ("y", "u1"), ("p", "?"), ("t", "<u8")])
    np.savez(
        directory / "0000.npz",
        events=events,
        timestamps=timestamps,
        traj=traj,
        range_meter=range_meter,
    )


class BlendPhysicalVzTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.split = self.root / "test"
        self.split.mkdir()
        _write_synthetic_sequence(self.split)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _submission(self, vz_model: list[float]) -> dict:
        return {"0": {"vx": [1.0, 2.0, 3.0], "vy": [4.0, 5.0, 6.0], "vz": vz_model}}

    def test_fusion_formula_and_weight_bounds(self) -> None:
        submission = self._submission([10.0, 10.0, 10.0])
        blended, meta = blend_submission(
            submission, self.split, weight_phy=0.5, smooth_window=3
        )
        # physical vz for a 100->40 range ramp over 2 s is ~+30 m/s.
        fused = np.asarray(blended["0"]["vz"], dtype=np.float64)
        physical = np.asarray(meta["0"]["vz_physical_min"], dtype=np.float64)
        self.assertGreater(physical, 0.0)
        np.testing.assert_allclose(fused, 0.5 * 30.0 + 0.5 * 10.0, atol=1.5)
        # vx/vy untouched
        self.assertEqual(blended["0"]["vx"], [1.0, 2.0, 3.0])
        self.assertEqual(blended["0"]["vy"], [4.0, 5.0, 6.0])

    def test_full_physical_weight(self) -> None:
        submission = self._submission([10.0, 10.0, 10.0])
        blended, _ = blend_submission(
            submission, self.split, weight_phy=1.0, smooth_window=3
        )
        fused = np.asarray(blended["0"]["vz"], dtype=np.float64)
        self.assertTrue(np.all(np.abs(fused - 30.0) < 1.5))

    def test_rejects_invalid_weights_and_windows(self) -> None:
        submission = self._submission([10.0, 10.0, 10.0])
        with self.assertRaises(ValueError):
            blend_submission(submission, self.split, weight_phy=1.5, smooth_window=3)
        with self.assertRaises(ValueError):
            blend_submission(submission, self.split, weight_phy=0.5, smooth_window=4)


if __name__ == "__main__":
    unittest.main()
