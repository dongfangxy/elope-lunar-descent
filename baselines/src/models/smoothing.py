from __future__ import annotations

import numpy as np


def smooth_velocity_sequences(
    predictions: np.ndarray,
    groups: np.ndarray,
    window: int = 0,
) -> np.ndarray:
    """Savitzky-Golay-smooth each predicted velocity component per sequence.

    ``predictions`` has shape (n_samples, 3); rows of the same group form one
    sequence and are smoothed independently. ``window=0`` disables smoothing
    and returns the input unchanged. Requires SciPy; raises if unavailable and
    a window is requested.
    """
    pred = np.asarray(predictions, dtype=np.float64)
    if pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError(f"predictions must have shape (n, 3), got {pred.shape}")
    groups_arr = np.asarray(groups)
    if groups_arr.shape[0] != pred.shape[0]:
        raise ValueError("groups length must equal the prediction count")

    window = int(window)
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    if window == 0:
        return pred.copy()

    try:
        from scipy.signal import savgol_filter
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "smoothing requires scipy; install it or set --smooth-window 0"
        ) from exc

    out = pred.copy()
    for group in np.unique(groups_arr):
        mask = groups_arr == group
        n = int(mask.sum())
        width = min(window, n if n % 2 == 1 else n - 1)
        if n < 3 or width < 3:
            continue
        for axis in range(3):
            out[mask, axis] = savgol_filter(
                pred[mask, axis], window_length=width, polyorder=2
            )
    return out
