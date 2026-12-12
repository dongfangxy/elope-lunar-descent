"""Physics-based egomotion estimation via motion-field inversion.

Events are accumulated into adjacent frames around each requested timestamp.
Dense optical flow is de-rotated with IMU body rates and inverted with the
planar-depth motion-field equations in the camera frame. The final velocity is
rotated into the global frame.
"""

from __future__ import annotations

import numpy as np


def _body_to_global(phi: float, theta: float, psi: float) -> np.ndarray:
    cp, sp = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cs, ss = np.cos(psi), np.sin(psi)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    rz = np.array([[cs, -ss, 0.0], [ss, cs, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _planar_depth(
    rho: float,
    n_camera: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    f: float,
) -> np.ndarray:
    """Return optical-axis depth for a plane anchored by the center range."""
    denom = n_camera[0] * x + n_camera[1] * y + n_camera[2] * f
    safe_denom = np.where(
        np.abs(denom) < 1e-6,
        np.where(denom < 0.0, -1e-6, 1e-6),
        denom,
    )
    depth = rho * n_camera[2] * f / safe_denom
    return np.clip(np.abs(depth), 1.0, 20000.0).astype(np.float64)


def _bin_frame(
    events_x: np.ndarray,
    events_y: np.ndarray,
    events_t: np.ndarray,
    lo: float,
    hi: float,
    size: int = 200,
    gaussian_sigma: float = 1.1827,
) -> np.ndarray:
    import cv2

    start = int(np.searchsorted(events_t, lo, side="left"))
    stop = int(np.searchsorted(events_t, hi, side="left"))
    x = events_x[start:stop].astype(np.intp)
    y = events_y[start:stop].astype(np.intp)
    frame = np.zeros((size, size), dtype=np.float32)
    np.add.at(frame, (y, x), 1.0)
    scale = float(np.percentile(frame, 99))
    if scale > 0.0:
        frame = np.clip(frame / scale, 0.0, 1.0)
    if gaussian_sigma > 0.0:
        frame = cv2.GaussianBlur(frame, (0, 0), gaussian_sigma)
    return 255.0 * frame


def _robust_lstsq(
    matrix: np.ndarray,
    target: np.ndarray,
    min_rows: int,
    iterations: int = 3,
) -> np.ndarray | None:
    keep = np.ones(target.shape[0], dtype=bool)
    solution = None
    for _ in range(iterations):
        if int(keep.sum()) < min_rows:
            return None
        solution = np.linalg.lstsq(matrix[keep], target[keep], rcond=None)[0]
        residual = np.abs(matrix @ solution - target)
        center = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - center)))
        threshold = center + 3.0 * max(1.4826 * mad, 0.05)
        keep &= residual <= threshold
    return solution


def estimate_velocity_sequence(
    seq,
    f: float = 173.4806,
    window_sec: float = 0.1,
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
    """Estimate world-frame velocity at every trajectory timestamp."""
    import cv2

    if not np.isfinite(window_sec) or window_sec <= 0.0:
        raise ValueError("window_sec must be finite and positive")
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError("f must be finite and positive")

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
        before = _bin_frame(
            seq.events_x, seq.events_y, seq.events_t_sec,
            float(timestamp - window_sec), float(timestamp), size,
            farneback_poly_sigma,
        )
        after = _bin_frame(
            seq.events_x, seq.events_y, seq.events_t_sec,
            float(timestamp), float(timestamp + window_sec), size,
            farneback_poly_sigma,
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
            backward,
            pixel_x + forward[:, :, 0],
            pixel_y + forward[:, :, 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        forward_backward_error = np.linalg.norm(
            forward + backward_at_forward, axis=2
        )
        magnitude = np.linalg.norm(forward, axis=2)
        valid = (
            (magnitude >= magnitude_threshold)
            & (forward_backward_error <= forward_backward_threshold)
        )
        if int(valid.sum()) < min_flow_pixels:
            continue

        phi, theta, psi = seq.traj[index, 6:9]
        rotation = _body_to_global(float(phi), float(theta), float(psi))
        normal_camera = rotation.T @ np.array([0.0, 0.0, 1.0])
        rho = float(
            np.interp(timestamp, seq.range_meter[:, 0], seq.range_meter[:, 1])
        )
        depth = _planar_depth(rho, normal_camera, xc, yc, f)
        if depth_smoothing_sigma > 0.0:
            depth = cv2.GaussianBlur(depth, (0, 0), depth_smoothing_sigma)

        p, q, r = seq.traj[index, 9:12]
        rotational_u = xc * yc / f * p - (f + xc * xc / f) * q + yc * r
        rotational_v = (f + yc * yc / f) * p - xc * yc / f * q - xc * r
        target_u = forward[:, :, 0] - rotational_u * window_sec
        target_v = forward[:, :, 1] - rotational_v * window_sec

        row_u = np.stack((-f / depth, np.zeros_like(depth), xc / depth), axis=-1)
        row_v = np.stack((np.zeros_like(depth), -f / depth, yc / depth), axis=-1)
        row_u *= window_sec
        row_v *= window_sec
        matrix = np.empty((2 * int(valid.sum()), 3), dtype=np.float64)
        target = np.empty(2 * int(valid.sum()), dtype=np.float64)
        matrix[0::2] = row_u[valid]
        matrix[1::2] = row_v[valid]
        target[0::2] = target_u[valid]
        target[1::2] = target_v[valid]
        velocity_camera = _robust_lstsq(
            matrix, target, min_rows=min_flow_pixels
        )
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
