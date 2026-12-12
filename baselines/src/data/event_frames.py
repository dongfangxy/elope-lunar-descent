"""Event-frame building and caching for encoder pretraining.

Events are accumulated into fixed-size intensity frames: each timestamp's
``0.5`` s history is split into five ``0.1`` s sub-frames and the next ``0.1`` s
interval forms the prediction target.  Frames are normalized jointly per window
(``log(1+count)`` then divide by the window's 99th percentile) so sparse and
dense windows share one scale, making the encoder density-insensitive.

The frame cache is built once and shared by pretraining, feature extraction and
downstream head evaluation.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

from src.data.io import SequenceData, list_npz_files, load_sequence

SENSOR_SIZE = 200


def _accumulate_frame(
    events_x: np.ndarray,
    events_y: np.ndarray,
    events_t: np.ndarray,
    lo: float,
    hi: float,
    size: int,
    gaussian_sigma: float,
) -> np.ndarray:
    start = int(np.searchsorted(events_t, lo, side="left"))
    stop = int(np.searchsorted(events_t, hi, side="left"))
    frame = np.zeros((size, size), dtype=np.float32)
    if start < stop:
        x = events_x[start:stop].astype(np.intp)
        y = events_y[start:stop].astype(np.intp)
        scale = float(size) / float(SENSOR_SIZE)
        x = np.clip((x * scale).astype(np.intp), 0, size - 1)
        y = np.clip((y * scale).astype(np.intp), 0, size - 1)
        np.add.at(frame, (y, x), 1.0)
    if gaussian_sigma > 0.0:
        import cv2

        frame = cv2.GaussianBlur(frame, (0, 0), gaussian_sigma)
    return frame


def _normalize(frames: np.ndarray, p99_floor: float = 1.0) -> np.ndarray:
    """log(1+count) then scale by the joint 99th percentile."""
    out = np.log1p(frames)
    p99 = float(np.percentile(out, 99))
    scale = max(p99, p99_floor)
    return out / scale


def build_window_frames(
    seq: SequenceData,
    index: int,
    window_sec: float = 0.5,
    n_frames: int = 5,
    size: int = 128,
    gaussian_sigma: float = 1.2,
) -> np.ndarray:
    """Return the ``(n_frames, size, size)`` normalized input frames at ``index``.

    Covers the interval ``[t - window_sec, t]`` split into ``n_frames`` equal
    sub-intervals.  Returns an all-zero ``(n_frames, size, size)`` array when the
    window holds no events.
    """
    t = float(seq.timestamps_sec[index])
    sub = window_sec / n_frames
    frames = np.zeros((n_frames, size, size), dtype=np.float32)
    for k in range(n_frames):
        lo = t - window_sec + k * sub
        hi = lo + sub
        frames[k] = _accumulate_frame(
            seq.events_x, seq.events_y, seq.events_t_sec, lo, hi, size, gaussian_sigma
        )
    # joint normalization across the window
    out = _normalize(frames)
    return out.astype(np.float32)


def build_next_frame(
    seq: SequenceData,
    index: int,
    frame_sec: float = 0.1,
    size: int = 128,
    gaussian_sigma: float = 1.2,
) -> np.ndarray:
    """Return the ``(size, size)`` normalized next-frame target at ``index``."""
    t = float(seq.timestamps_sec[index])
    frame = _accumulate_frame(
        seq.events_x, seq.events_y, seq.events_t_sec, t, t + frame_sec, size, gaussian_sigma
    )
    return _normalize(frame).astype(np.float32)


def next_frame_valid(
    seq: SequenceData,
    index: int,
    frame_sec: float = 0.1,
    min_events: int = 5,
) -> bool:
    t = float(seq.timestamps_sec[index])
    start = int(np.searchsorted(seq.events_t_sec, t, side="left"))
    stop = int(np.searchsorted(seq.events_t_sec, t + frame_sec, side="left"))
    return (stop - start) >= min_events


def window_has_events(
    seq: SequenceData,
    index: int,
    window_sec: float = 0.5,
    min_events: int = 1,
) -> bool:
    t = float(seq.timestamps_sec[index])
    start = int(np.searchsorted(seq.events_t_sec, t - window_sec, side="left"))
    stop = int(np.searchsorted(seq.events_t_sec, t, side="left"))
    return (stop - start) >= min_events


def cache_all_frames(
    dataset_root: Path,
    out_dir: Path,
    meta_path: Path,
    window_sec: float = 0.5,
    n_frames: int = 5,
    size: int = 128,
    gaussian_sigma: float = 1.2,
    frame_sec: float = 0.1,
    min_events: int = 5,
    max_sequences: int | None = None,
) -> dict:
    """Build one NPZ per sequence (memory-friendly) under ``out_dir``.

    Each ``seq_<gid>.npz`` holds ``frames (120,n_frames,size,size) float16``,
    ``next (120,size,size) float16``, ``valid (120,) bool`` and ``phase int8``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    build_meta: dict = {}
    total_samples = 0
    n_valid = 0
    for phase, split in (("train", "train"), ("test", "test")):
        files = list_npz_files(dataset_root / split)
        if max_sequences is not None:
            files = files[:max_sequences]
        for fp in files:
            seq = load_sequence(fp)
            gid = int(seq.sequence_id)
            n_ts = len(seq.timestamps_sec)
            frames = np.zeros((n_ts, n_frames, size, size), dtype=np.float16)
            nxt = np.zeros((n_ts, size, size), dtype=np.float16)
            valid = np.zeros(n_ts, dtype=bool)
            phase_arr = np.full(n_ts, 0 if phase == "train" else 1, dtype=np.int8)
            rates = np.asarray(seq.traj[:, 9:12], dtype=np.float32)
            for index in range(n_ts):
                has_events = window_has_events(seq, index, window_sec)
                valid[index] = has_events and next_frame_valid(
                    seq, index, frame_sec, min_events
                )
                if not has_events:
                    continue
                frames[index] = build_window_frames(
                    seq, index, window_sec, n_frames, size, gaussian_sigma
                ).astype(np.float16)
                nxt[index] = build_next_frame(
                    seq, index, frame_sec, size, gaussian_sigma
                ).astype(np.float16)
            np.savez_compressed(
                out_dir / f"seq_{gid:04d}.npz",
                frames=frames,
                next=nxt,
                valid=valid,
                phase=phase_arr,
                rates=rates,
            )
            build_meta[str(gid)] = {
                "phase": phase,
                "n_samples": n_ts,
                "n_valid": int(np.sum(valid)),
            }
            total_samples += n_ts
            n_valid += int(np.sum(valid))
    meta = {
        "schema_version": 1,
        "window_sec": window_sec,
        "n_frames": n_frames,
        "frame_sec": frame_sec,
        "size": size,
        "gaussian_sigma": gaussian_sigma,
        "min_events": min_events,
        "normalization": "log1p then divide by window 99th percentile",
        "total_samples": total_samples,
        "n_valid": n_valid,
        "per_sequence": build_meta,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
