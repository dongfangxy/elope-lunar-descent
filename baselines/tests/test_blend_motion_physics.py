from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np

from scripts.blend_motion_physics import blend_submission


def _write_synthetic_sequence(directory: Path) -> None:
    timestamps = np.array([0.0, 1.0, 2.0])
    range_meter = np.array([[0.0, 100.0], [2.0, 40.0]])
    traj = np.zeros((3, 12), dtype=np.float64)
    traj[:, 6:9] = 0.0
    traj[:, 9:12] = 0.0
    traj[:, :6] = np.nan
    events = np.zeros(0, dtype=[("x", "u1"), ("y", "u1"), ("p", "?"), ("t", "<u8")])
    np.savez(
        directory / "0000.npz",
        events=events,
        timestamps=timestamps,
        traj=traj,
        range_meter=range_meter,
    )


class BlendMotionPhysicsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.split = self.root / "test"
        self.split.mkdir()
        _write_synthetic_sequence(self.split)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _submission(self) -> dict:
        return {"0": {"vx": [1.0, 2.0, 3.0], "vy": [4.0, 5.0, 6.0], "vz": [10.0, 10.0, 10.0]}}

    def test_full_physical_vz_blend(self) -> None:
        # weight_h=0 keeps vx/vy model; weight_vz=1 uses physical vz only
        blended, meta = blend_submission(
            self._submission(), self.split, weight_h=0.0, weight_vz=1.0, smooth_window=3
        )
        self.assertEqual(blended["0"]["vx"], [1.0, 2.0, 3.0])
        self.assertEqual(blended["0"]["vy"], [4.0, 5.0, 6.0])
        fused = np.asarray(blended["0"]["vz"], dtype=np.float64)
        # range 100->40 over 2 s => physical vz ~ +30
        self.assertTrue(np.all(np.abs(fused - 30.0) < 2.0))

    def test_model_only_keeps_input(self) -> None:
        blended, _ = blend_submission(
            self._submission(), self.split, weight_h=0.0, weight_vz=0.0, smooth_window=3
        )
        self.assertEqual(blended["0"]["vx"], [1.0, 2.0, 3.0])
        self.assertEqual(blended["0"]["vz"], [10.0, 10.0, 10.0])

    def test_rejects_invalid_weights(self) -> None:
        with self.assertRaises(ValueError):
            blend_submission(
                self._submission(), self.split, weight_h=1.5, weight_vz=0.5, smooth_window=3
            )
        with self.assertRaises(ValueError):
            blend_submission(
                self._submission(), self.split, weight_h=0.3, weight_vz=0.5, smooth_window=4
            )


if __name__ == "__main__":
    unittest.main()
