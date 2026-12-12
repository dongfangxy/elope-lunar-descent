from __future__ import annotations

import numpy as np


def estimate_vz_from_range_meter(range_meter: np.ndarray, timestamps_sec: np.ndarray) -> np.ndarray:
    rt = range_meter[:, 0]
    rd = range_meter[:, 1]
    d_interp = np.interp(timestamps_sec, rt, rd)
    dt = np.gradient(timestamps_sec)
    dd = np.gradient(d_interp)
    vz = -dd / np.maximum(dt, 1e-6)
    return vz.astype(np.float64)


def fuse_velocity(
    pred_v: np.ndarray,
    range_meter: np.ndarray,
    timestamps_sec: np.ndarray,
    vz_weight: float = 0.3,
) -> np.ndarray:
    out = np.array(pred_v, dtype=np.float64, copy=True)
    vz_phy = estimate_vz_from_range_meter(range_meter, timestamps_sec)
    out[:, 2] = (1.0 - vz_weight) * out[:, 2] + vz_weight * vz_phy
    return out
