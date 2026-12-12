"""Experimental adaptive-window motion-field estimation.

The champion SOMIS-LAB pipeline uses adaptive event truncation (AET): the
window around each timestamp expands until it holds enough events.  The default
motion-field estimator uses a fixed window, which starves sparse sequences of
events.  This module reproduces the motion-field inversion with a per-timestamp
adaptive window (expand ``window_sec`` until ``min_events`` are in view, capped
at ``max_window_sec``) and exposes it as a drop-in ``estimate_velocity_sequence``
so the existing fusion pipeline can be re-run.

This is experimental: it is not wired into the production submission scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.motion_field import estimate_velocity_sequence, _bin_frame, _planar_depth, _robust_lstsq, _body_to_global
import cv2


def _adaptive_bounds(
    events_t: np.ndarray,
    timestamp: float,
    window_sec: float,
    min_events: int,
    max_window_sec: float,
) -> tuple[float, float]:
    lo = timestamp - window_sec
    hi = timestamp + window_sec
    for _ in range(8):
        start = int(np.searchsorted(events_t, lo, side="left"))
        stop = int(np.searchsorted(events_t, hi, side="left"))
        if stop - start >= min_events or window_sec >= max_window_sec:
            break
        window_sec = min(window_sec * 1.5, max_window_sec)
        lo = timestamp - window_sec
        hi = timestamp + window_sec
    return lo, hi


def estimate_velocity_sequence_adaptive(
    seq,
    f: float = 173.4806,
    window_sec: float = 0.1,
    min_events: int = 3000,
    max_window_sec: float = 1.0,
    farneback_pyr_scale: float = 0.5048,
    farneback_levels: int = 5,
    farneback_winsize: int = 15,
    farneback_iterations: int = 4,
    farneback_poly_n: int = 5,
    farneback_poly_sigma: float = 1.1827,
    forward_backward_threshold: float = 5.6431,
    magnitude_threshold: float = 0.5,
    depth_smoothing_sigma: float = 8.1066,
    min_flow_pixels: int = 100,
) -> np.ndarray:
    """Adaptive-window version of ``estimate_velocity_sequence``."""
    timestamps = seq.timestamps_sec
    size = 200
    center = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    xc = (xx - center).astype(np.float64)
    yc = (yy - center).astype(np.float64)
    pixel_x = xx.astype(np.float32)
    pixel_y = yy.astype(np.float32)
    velocity = np.full((len(timestamps), 3), np.nan, dtype=np.float64)

    for index, timestamp in enumerate(timestamps):
        lo_b, hi_b = _adaptive_bounds(
            seq.events_t_sec, float(timestamp), window_sec, min_events, max_window_sec
        )
        lo_a, hi_a = _adaptive_bounds(
            seq.events_t_sec, float(timestamp), window_sec, min_events, max_window_sec
        )
        # mirror around timestamp for before/after halves using the chosen window
        half = hi_b - float(timestamp)
        before = _bin_frame(
            seq.events_x, seq.events_y, seq.events_t_sec,
            float(timestamp) - half, float(timestamp), size, farneback_poly_sigma,
        )
        after = _bin_frame(
            seq.events_x, seq.events_y, seq.events_t_sec,
            float(timestamp), float(timestamp) + half, size, farneback_poly_sigma,
        )
        if np.count_nonzero(before) < 50 or np.count_nonzero(after) < 50:
            continue
        forward = cv2.calcOpticalFlowFarneback(
            before, after, None, farneback_pyr_scale, farneback_levels,
            farneback_winsize, farneback_iterations, farneback_poly_n,
            farneback_poly_sigma, 0,
        )
        backward = cv2.calcOpticalFlowFarneback(
            after, before, None, farneback_pyr_scale, farneback_levels,
            farneback_winsize, farneback_iterations, farneback_poly_n,
            farneback_poly_sigma, 0,
        )
        backward_at_forward = cv2.remap(
            backward, pixel_x + forward[:, :, 0], pixel_y + forward[:, :, 1],
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        fwd_err = np.linalg.norm(forward + backward_at_forward, axis=2)
        magnitude = np.linalg.norm(forward, axis=2)
        valid = (magnitude >= magnitude_threshold) & (fwd_err <= forward_backward_threshold)
        if int(valid.sum()) < min_flow_pixels:
            continue
        phi, theta, psi = seq.traj[index, 6:9]
        rotation = _body_to_global(float(phi), float(theta), float(psi))
        normal_camera = rotation.T @ np.array([0.0, 0.0, 1.0])
        rho = float(np.interp(timestamp, seq.range_meter[:, 0], seq.range_meter[:, 1]))
        depth = _planar_depth(rho, normal_camera, xc, yc, f)
        if depth_smoothing_sigma > 0.0:
            depth = cv2.GaussianBlur(depth, (0, 0), depth_smoothing_sigma)
        p, q, r = seq.traj[index, 9:12]
        rotational_u = xc * yc / f * p - (f + xc * xc / f) * q + yc * r
        rotational_v = (f + yc * yc / f) * p - xc * yc / f * q - xc * r
        target_u = forward[:, :, 0] - rotational_u * half
        target_v = forward[:, :, 1] - rotational_v * half
        row_u = np.stack((-f / depth, np.zeros_like(depth), xc / depth), axis=-1) * half
        row_v = np.stack((np.zeros_like(depth), -f / depth, yc / depth), axis=-1) * half
        matrix = np.empty((2 * int(valid.sum()), 3), dtype=np.float64)
        target = np.empty(2 * int(valid.sum()), dtype=np.float64)
        matrix[0::2] = row_u[valid]
        matrix[1::2] = row_v[valid]
        target[0::2] = target_u[valid]
        target[1::2] = target_v[valid]
        velocity_camera = _robust_lstsq(matrix, target, min_rows=min_flow_pixels)
        if velocity_camera is not None:
            velocity[index] = rotation @ velocity_camera

    finite_rows = np.all(np.isfinite(velocity), axis=1)
    if int(finite_rows.sum()) < 2:
        return np.nan_to_num(velocity)
    finite_indices = np.flatnonzero(finite_rows)
    all_indices = np.arange(velocity.shape[0])
    for axis in range(3):
        velocity[:, axis] = np.interp(
            all_indices, finite_indices, velocity[finite_rows, axis]
        )
    return velocity


if __name__ == "__main__":
    # quick smoke on one sparse sequence
    from src.data.io import load_sequence
    from src.validation.metrics import sequence_normalized_velocity_error

    seq = load_sequence("elope_dataset/train/0022.npz")
    y = seq.traj[:, 3:6]
    a = seq.traj[:, 2]
    for min_events in [2000, 5000, 8000]:
        mv = np.clip(estimate_velocity_sequence_adaptive(seq, min_events=min_events), -200, 200)
        sc = sequence_normalized_velocity_error(y, mv, a)
        print(f"seq 22 adaptive min_events={min_events}: 3D score={sc:.5f}")
