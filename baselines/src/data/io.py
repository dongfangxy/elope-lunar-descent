from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SequenceData:
    sequence_id: str
    events_x: np.ndarray
    events_y: np.ndarray
    events_p: np.ndarray
    events_t_sec: np.ndarray
    timestamps_sec: np.ndarray
    traj: np.ndarray
    range_meter: np.ndarray


def _resolve_range_meter(npz_obj: np.lib.npyio.NpzFile) -> np.ndarray:
    if "range_meter" in npz_obj.files:
        return np.asarray(npz_obj["range_meter"], dtype=np.float64)
    if "rangemeter" in npz_obj.files:
        return np.asarray(npz_obj["rangemeter"], dtype=np.float64)
    raise KeyError("Missing range meter key, expected 'range_meter' or 'rangemeter'")


def _extract_events(
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if events.dtype.names and {"x", "y", "p", "t"}.issubset(events.dtype.names):
        x = np.asarray(events["x"])
        y = np.asarray(events["y"])
        p = np.asarray(events["p"])
        t = np.asarray(events["t"], dtype=np.float64)
        return x, y, p, t

    events2d = np.asarray(events)
    if events2d.ndim != 2 or events2d.shape[1] < 4:
        raise ValueError(f"Unsupported events shape: {events2d.shape}")
    return (
        events2d[:, 0],
        events2d[:, 1],
        events2d[:, 2],
        np.asarray(events2d[:, 3], dtype=np.float64),
    )


def load_sequence(npz_path: str | Path) -> SequenceData:
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as data:
        events = data["events"]
        timestamps_sec = np.asarray(data["timestamps"], dtype=np.float64)
        traj = np.asarray(data["traj"], dtype=np.float64)
        range_meter = _resolve_range_meter(data)

    ex, ey, ep, et = _extract_events(events)
    et_sec = et / 1_000_000.0
    return SequenceData(
        sequence_id=npz_path.stem,
        events_x=ex,
        events_y=ey,
        events_p=ep,
        events_t_sec=et_sec,
        timestamps_sec=timestamps_sec,
        traj=traj,
        range_meter=range_meter,
    )


def list_npz_files(split_dir: str | Path) -> list[Path]:
    split_dir = Path(split_dir)
    return sorted(split_dir.glob("*.npz"))


def load_split(split_dir: str | Path) -> list[SequenceData]:
    return [load_sequence(p) for p in list_npz_files(split_dir)]


def validate_sequence(seq: SequenceData) -> dict:
    issues: list[str] = []
    event_arrays = {
        "events_x": seq.events_x,
        "events_y": seq.events_y,
        "events_p": seq.events_p,
        "events_t_sec": seq.events_t_sec,
    }

    for name, values in event_arrays.items():
        if values.ndim != 1:
            issues.append(f"{name} shape invalid: {values.shape}")
        elif not np.all(np.isfinite(values)):
            issues.append(f"{name} contains non-finite values")

    event_lengths = [
        values.shape[0] for values in event_arrays.values() if values.ndim == 1
    ]
    if len(event_lengths) == len(event_arrays):
        if len(set(event_lengths)) != 1:
            issues.append(f"event array lengths differ: {event_lengths}")
        elif event_lengths[0] == 0:
            issues.append("events are empty")

    timestamps_valid = seq.timestamps_sec.ndim == 1
    if not timestamps_valid:
        issues.append(f"timestamps shape invalid: {seq.timestamps_sec.shape}")
    else:
        if seq.timestamps_sec.size == 0:
            issues.append("timestamps are empty")
        if not np.all(np.isfinite(seq.timestamps_sec)):
            issues.append("timestamps contain non-finite values")
        if np.any(np.diff(seq.timestamps_sec) < 0):
            issues.append("timestamps not monotonic increasing")

    traj_valid = seq.traj.ndim == 2 and seq.traj.shape[1] == 12
    if not traj_valid:
        issues.append(f"traj shape invalid: {seq.traj.shape}")
    else:
        if timestamps_valid and seq.traj.shape[0] != seq.timestamps_sec.shape[0]:
            issues.append(
                "traj and timestamps row counts differ: "
                f"{seq.traj.shape[0]} != {seq.timestamps_sec.shape[0]}"
            )
        if not np.all(np.isfinite(seq.traj[:, 6:12])):
            issues.append("traj input columns 6:12 contain non-finite values")

    range_valid = seq.range_meter.ndim == 2 and seq.range_meter.shape[1] == 2
    if not range_valid:
        issues.append(f"range_meter shape invalid: {seq.range_meter.shape}")
    else:
        if seq.range_meter.shape[0] == 0:
            issues.append("range_meter is empty")
        if not np.all(np.isfinite(seq.range_meter)):
            issues.append("range_meter contains non-finite values")
        if np.any(np.diff(seq.range_meter[:, 0]) < 0):
            issues.append("range meter time not monotonic increasing")

    if seq.events_t_sec.ndim == 1 and np.any(np.diff(seq.events_t_sec) < 0):
        issues.append("events time not monotonic increasing")

    return {
        "sequence_id": seq.sequence_id,
        "ok": len(issues) == 0,
        "issues": issues,
    }


def summarize_split(seqs: Iterable[SequenceData]) -> dict:
    seqs = list(seqs)
    events_n = np.array([s.events_t_sec.shape[0] for s in seqs], dtype=np.int64)
    t_len = np.array([s.timestamps_sec.shape[0] for s in seqs], dtype=np.int64)
    r_len = np.array([s.range_meter.shape[0] for s in seqs], dtype=np.int64)
    return {
        "count": int(len(seqs)),
        "events_min": int(events_n.min()) if len(events_n) else 0,
        "events_max": int(events_n.max()) if len(events_n) else 0,
        "events_mean": float(events_n.mean()) if len(events_n) else 0.0,
        "timestamps_len_unique": sorted(set(int(v) for v in t_len.tolist())),
        "range_meter_len_min": int(r_len.min()) if len(r_len) else 0,
        "range_meter_len_max": int(r_len.max()) if len(r_len) else 0,
    }
