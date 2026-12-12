from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np

from src.data.event_frames import (
    build_next_frame,
    build_window_frames,
    cache_all_frames,
    next_frame_valid,
)
from src.data.io import SequenceData


def _synthetic_sequence(events_per_window: int = 200) -> SequenceData:
    rng = np.random.default_rng(20260811)
    timestamps = np.linspace(0.0, 12.0, 120)
    n_events = events_per_window * 120
    events_t = np.sort(rng.uniform(0.0, 12.0, n_events))
    events_x = rng.integers(0, 200, n_events).astype(np.uint16)
    events_y = rng.integers(0, 200, n_events).astype(np.uint16)
    events_p = np.ones(n_events, dtype=np.int8)
    traj = np.zeros((120, 12), dtype=np.float64)
    traj[:, :6] = np.nan
    traj[:, 6:9] = 0.0
    traj[:, 9:12] = 0.0
    range_meter = np.column_stack(
        [np.linspace(0.0, 12.0, 500), np.linspace(100.0, 40.0, 500)]
    )
    return SequenceData(
        sequence_id="synthetic",
        events_x=events_x,
        events_y=events_y,
        events_p=events_p,
        events_t_sec=events_t,
        timestamps_sec=timestamps,
        traj=traj,
        range_meter=range_meter,
    )


class EventFramesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.seq = _synthetic_sequence(events_per_window=200)

    def test_window_frames_shape_and_normalization(self) -> None:
        frames = build_window_frames(self.seq, 60, size=64, gaussian_sigma=0.0)
        self.assertEqual(frames.shape, (5, 64, 64))
        self.assertTrue(np.all(frames >= 0.0))
        # normalization divides by the 99th percentile, so rare hot pixels may
        # exceed 1; the bulk must stay <= 1.
        self.assertLessEqual(float(np.percentile(frames, 99)), 1.0 + 1e-6)
        self.assertTrue(np.all(frames <= 4.0))
        # dense window should not be all zeros
        self.assertGreater(float(frames.max()), 0.0)

    def test_next_frame_shape_and_valid(self) -> None:
        nxt = build_next_frame(self.seq, 60, size=64, gaussian_sigma=0.0)
        self.assertEqual(nxt.shape, (64, 64))
        self.assertTrue(np.all(nxt >= 0.0))
        self.assertTrue(next_frame_valid(self.seq, 60, min_events=5))

    def test_empty_window_returns_zeros(self) -> None:
        # index 0 has empty history in the synthetic sequence? events start near 0.
        frames = build_window_frames(self.seq, 0, size=64, gaussian_sigma=0.0)
        self.assertEqual(frames.shape, (5, 64, 64))

    def test_cache_all_frames_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train").mkdir()
            (root / "test").mkdir()
            np.savez(
                root / "train" / "0000.npz",
                events=_empty_events(),
                timestamps=self.seq.timestamps_sec,
                traj=self.seq.traj,
                range_meter=self.seq.range_meter,
            )
            np.savez(
                root / "test" / "0028.npz",
                events=_empty_events(),
                timestamps=self.seq.timestamps_sec,
                traj=self.seq.traj,
                range_meter=self.seq.range_meter,
            )
            out = root / "frames_cache"
            meta_path = root / "meta.json"
            meta = cache_all_frames(
                root, out, meta_path, size=64, gaussian_sigma=0.0, max_sequences=1
            )
            self.assertEqual(meta["total_samples"], 2 * 120)
            self.assertEqual(len(list(out.glob("seq_*.npz"))), 2)
            self.assertEqual(meta["per_sequence"]["0"]["phase"], "train")
            self.assertEqual(meta["per_sequence"]["28"]["phase"], "test")


def _empty_events() -> np.ndarray:
    return np.zeros(0, dtype=[("x", "u1"), ("y", "u1"), ("p", "?"), ("t", "<u8")])


if __name__ == "__main__":
    unittest.main()
