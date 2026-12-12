from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from src.data.event_frames import cache_all_frames
from src.data.io import SequenceData
from src.models.pretrain_engine import FramePretrainDataset, extract_features, pretrain_encoder


def _write_synthetic_sequence(directory: Path) -> None:
    rng = np.random.default_rng(20260811)
    timestamps = np.linspace(0.0, 6.0, 60)
    n_events = 5000
    events_t = np.sort(rng.uniform(0.0, 6.0, n_events))
    events_x = rng.integers(0, 200, n_events).astype(np.uint16)
    events_y = rng.integers(0, 200, n_events).astype(np.uint16)
    events_p = np.ones(n_events, dtype=np.int8)
    traj = np.zeros((60, 12), dtype=np.float64)
    traj[:, :6] = np.nan
    traj[:, 6:9] = 0.0
    traj[:, 9:12] = 0.0
    range_meter = np.column_stack([np.linspace(0.0, 6.0, 200), np.linspace(100.0, 50.0, 200)])
    events = np.zeros(n_events, dtype=[("x", "u1"), ("y", "u1"), ("p", "?"), ("t", "<u8")])
    events["x"] = events_x
    events["y"] = events_y
    events["p"] = events_p
    events["t"] = (events_t * 1e6).astype(np.uint64)
    np.savez(
        directory / "0000.npz",
        events=events,
        timestamps=timestamps,
        traj=traj,
        range_meter=range_meter,
    )


class PretrainEngineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        split = self.root / "train"
        split.mkdir()
        _write_synthetic_sequence(split)
        self.cache = self.root / "frames_cache"
        cache_all_frames(
            self.root, self.cache, self.root / "meta.json", size=64, gaussian_sigma=0.0
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dataset_length_and_item_shape(self) -> None:
        ds = FramePretrainDataset(self.cache, require_valid=True)
        self.assertGreater(len(ds), 0)
        frames, nxt, rates = ds[0]
        self.assertEqual(tuple(frames.shape), (5, 64, 64))
        self.assertEqual(tuple(nxt.shape), (64, 64))
        self.assertEqual(tuple(rates.shape), (3,))

    def test_pretrain_smoke_and_feature_shape(self) -> None:
        encoder, history = pretrain_encoder(
            self.cache,
            torch.device("cpu"),
            epochs=2,
            batch_size=8,
            lr=1e-3,
            random_state=42,
        )
        self.assertEqual(len(history), 2)
        self.assertTrue(np.isfinite(history).all())
        feats, groups, phase = extract_features(encoder, self.cache, torch.device("cpu"))
        self.assertEqual(feats.shape[1], encoder.out_dim)
        self.assertEqual(feats.shape[0], groups.shape[0])


if __name__ == "__main__":
    unittest.main()
