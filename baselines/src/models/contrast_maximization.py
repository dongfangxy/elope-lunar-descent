"""Adaptive frequency-domain contrast maximization for event-camera motion.

The ELOPE winner used density-adaptive event windows and maximized the
high-frequency energy of a differentiated Image of Warped Events (IWE).  This
module implements those two ingredients with a deterministic local search
around a physics-based velocity seed.  The local spectral landscape is exposed
as model features so a downstream regressor can reject unreliable estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.models.motion_field import _body_to_global, _planar_depth


FOCAL = 173.0
SIZE = 200
CENTER = (SIZE - 1) / 2.0


@dataclass(frozen=True)
class AdaptiveEventWindow:
    indices: np.ndarray
    half_window_sec: float
    raw_event_count: int

    @property
    def used_event_count(self) -> int:
        return int(self.indices.size)


@dataclass(frozen=True)
class PreparedCMaxWindow:
    ex: np.ndarray
    ey: np.ndarray
    dt: np.ndarray
    xc: np.ndarray
    yc: np.ndarray
    depth: np.ndarray
    rotational_u: np.ndarray
    rotational_v: np.ndarray
    camera_to_world: np.ndarray
    focal: float
    half_window_sec: float
    raw_event_count: int
    used_event_count: int
    plane_normal_camera: np.ndarray | None = None
    range_center: float | None = None
    body_rates: np.ndarray | None = None


@dataclass(frozen=True)
class WarpJacobianDiagnostics:
    """Area-deformation diagnostics for the event-to-reference warp."""

    min_determinant: float
    p05_determinant: float
    median_determinant: float
    max_determinant: float
    min_absolute_determinant: float
    contraction_fraction: float
    fold_fraction: float
    mean_penalty: float
    max_penalty: float


@dataclass(frozen=True)
class RegularizedSpectralEvaluation:
    """Raw spectral score and optional geometric anti-collapse objective."""

    objective: float
    spectral_score: float
    valid_fraction: float
    collapse_penalty: float
    jacobian: WarpJacobianDiagnostics


@dataclass(frozen=True)
class SpectralCMaxEstimate:
    velocity_camera: np.ndarray
    seed_score: float
    final_score: float
    axis_gradient: np.ndarray
    axis_curvature: np.ndarray
    valid_fraction: float
    half_window_sec: float
    raw_event_count: int
    used_event_count: int
    seed_objective: float = 0.0
    final_objective: float = 0.0
    collapse_penalty: float = 0.0
    min_jacobian_determinant: float = 1.0
    fold_fraction: float = 0.0


def _validate_window_parameters(
    min_half_window_sec: float,
    max_half_window_sec: float,
    min_events: int,
    max_events: int,
) -> tuple[float, float, int, int]:
    min_half = float(min_half_window_sec)
    max_half = float(max_half_window_sec)
    min_count = int(min_events)
    max_count = int(max_events)
    if not np.isfinite(min_half) or min_half <= 0.0:
        raise ValueError("min_half_window_sec must be finite and positive")
    if not np.isfinite(max_half) or max_half < min_half:
        raise ValueError("max_half_window_sec must be finite and >= the minimum")
    if min_count < 1:
        raise ValueError("min_events must be positive")
    if max_count < min_count:
        raise ValueError("max_events must be >= min_events")
    return min_half, max_half, min_count, max_count


def _event_bounds(events_t: np.ndarray, tref: float, half_window: float) -> tuple[int, int]:
    start = int(np.searchsorted(events_t, tref - half_window, side="left"))
    stop = int(np.searchsorted(events_t, tref + half_window, side="left"))
    return start, stop


def select_adaptive_event_window(
    events_t: np.ndarray,
    tref: float,
    min_half_window_sec: float = 0.1,
    max_half_window_sec: float = 0.5,
    min_events: int = 7000,
    max_events: int = 12000,
) -> AdaptiveEventWindow:
    """Select the shortest symmetric window with enough events, then cap it.

    When the minimum event count cannot be reached, the maximum temporal window
    is retained.  Dense windows are uniformly subsampled without randomness.
    """
    et = np.asarray(events_t, dtype=np.float64)
    if et.ndim != 1 or not np.all(np.isfinite(et)):
        raise ValueError("events_t must be a finite one-dimensional array")
    if et.size > 1 and np.any(et[1:] < et[:-1]):
        raise ValueError("events_t must be sorted")
    if not np.isfinite(tref):
        raise ValueError("tref must be finite")
    min_half, max_half, min_count, max_count = _validate_window_parameters(
        min_half_window_sec, max_half_window_sec, min_events, max_events
    )

    min_start, min_stop = _event_bounds(et, float(tref), min_half)
    if min_stop - min_start >= min_count:
        half_window = min_half
        start, stop = min_start, min_stop
    else:
        max_start, max_stop = _event_bounds(et, float(tref), max_half)
        if max_stop - max_start < min_count:
            half_window = max_half
            start, stop = max_start, max_stop
        else:
            low = min_half
            high = max_half
            for _ in range(32):
                midpoint = 0.5 * (low + high)
                mid_start, mid_stop = _event_bounds(et, float(tref), midpoint)
                if mid_stop - mid_start >= min_count:
                    high = midpoint
                else:
                    low = midpoint
            half_window = float(np.nextafter(high, np.inf))
            start, stop = _event_bounds(et, float(tref), half_window)

    raw_count = stop - start
    if raw_count <= max_count:
        indices = np.arange(start, stop, dtype=np.int64)
    elif max_count == 1:
        indices = np.array([start + raw_count // 2], dtype=np.int64)
    else:
        offsets = (
            np.arange(max_count, dtype=np.int64) * (raw_count - 1) // (max_count - 1)
        )
        indices = start + offsets
    return AdaptiveEventWindow(indices, half_window, raw_count)


def prepare_cmax_window(
    seq,
    idx: int,
    min_half_window_sec: float = 0.1,
    max_half_window_sec: float = 0.5,
    min_events: int = 7000,
    max_events: int = 12000,
    focal: float = FOCAL,
    size: int = SIZE,
) -> PreparedCMaxWindow:
    if idx < 0 or idx >= len(seq.timestamps_sec):
        raise IndexError(f"trajectory index out of range: {idx}")
    if not np.isfinite(focal) or focal <= 0.0:
        raise ValueError("focal must be finite and positive")
    if int(size) < 2:
        raise ValueError("size must be at least two")

    tref = float(seq.timestamps_sec[idx])
    selected = select_adaptive_event_window(
        seq.events_t_sec,
        tref,
        min_half_window_sec=min_half_window_sec,
        max_half_window_sec=max_half_window_sec,
        min_events=min_events,
        max_events=max_events,
    )
    event_indices = selected.indices
    ex = np.asarray(seq.events_x[event_indices], dtype=np.float64)
    ey = np.asarray(seq.events_y[event_indices], dtype=np.float64)
    dt = np.asarray(seq.events_t_sec[event_indices], dtype=np.float64) - tref
    center = (int(size) - 1) / 2.0
    xc = ex - center
    yc = ey - center

    phi, theta, psi = np.asarray(seq.traj[idx, 6:9], dtype=np.float64)
    camera_to_world = _body_to_global(float(phi), float(theta), float(psi))
    normal_camera = camera_to_world.T @ np.array([0.0, 0.0, 1.0])
    rho = float(np.interp(tref, seq.range_meter[:, 0], seq.range_meter[:, 1]))
    depth = _planar_depth(rho, normal_camera, xc, yc, float(focal))

    p, q, r = np.asarray(seq.traj[idx, 9:12], dtype=np.float64)
    rotational_u = (
        xc * yc / focal * p - (focal + xc * xc / focal) * q + yc * r
    )
    rotational_v = (
        (focal + yc * yc / focal) * p - xc * yc / focal * q - xc * r
    )
    return PreparedCMaxWindow(
        ex=ex,
        ey=ey,
        dt=dt,
        xc=xc,
        yc=yc,
        depth=depth,
        rotational_u=rotational_u,
        rotational_v=rotational_v,
        camera_to_world=camera_to_world,
        focal=float(focal),
        half_window_sec=selected.half_window_sec,
        raw_event_count=selected.raw_event_count,
        used_event_count=selected.used_event_count,
        plane_normal_camera=normal_camera.copy(),
        range_center=rho,
        body_rates=np.array([p, q, r], dtype=np.float64),
    )


def _bilinear_iwe(
    warped_x: np.ndarray, warped_y: np.ndarray, size: int = SIZE
) -> tuple[np.ndarray, float]:
    wx = np.asarray(warped_x, dtype=np.float64)
    wy = np.asarray(warped_y, dtype=np.float64)
    if wx.shape != wy.shape or wx.ndim != 1:
        raise ValueError("warped coordinates must be one-dimensional with equal shape")
    image = np.zeros((int(size), int(size)), dtype=np.float32)
    if wx.size == 0:
        return image, 0.0

    valid = (
        np.isfinite(wx)
        & np.isfinite(wy)
        & (wx >= 0.0)
        & (wx <= size - 1)
        & (wy >= 0.0)
        & (wy <= size - 1)
    )
    if not np.any(valid):
        return image, 0.0
    x = wx[valid]
    y = wy[valid]
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, size - 1)
    y1 = np.minimum(y0 + 1, size - 1)
    dx = (x - x0).astype(np.float32)
    dy = (y - y0).astype(np.float32)
    np.add.at(image, (y0, x0), (1.0 - dx) * (1.0 - dy))
    np.add.at(image, (y0, x1), dx * (1.0 - dy))
    np.add.at(image, (y1, x0), (1.0 - dx) * dy)
    np.add.at(image, (y1, x1), dx * dy)
    return image, float(np.mean(valid))


@lru_cache(maxsize=16)
def _gaussian_high_pass(size: int, cutoff_sigma: float) -> np.ndarray:
    frequency = np.fft.fftfreq(int(size)) * int(size)
    fy, fx = np.meshgrid(frequency, frequency, indexing="ij")
    radius_squared = fx * fx + fy * fy
    high_pass = 1.0 - np.exp(
        -radius_squared / (2.0 * float(cutoff_sigma) * float(cutoff_sigma))
    )
    high_pass[0, 0] = 0.0
    return high_pass


def high_frequency_energy_ratio(
    iwe: np.ndarray, cutoff_sigma: float = 30.0
) -> float:
    """Return the Gaussian-high-pass energy fraction of the Sobel IWE."""
    import cv2

    image = np.asarray(iwe, dtype=np.float32)
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError("iwe must be a square two-dimensional image")
    if not np.isfinite(cutoff_sigma) or cutoff_sigma <= 0.0:
        raise ValueError("cutoff_sigma must be finite and positive")
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    gradient_magnitude = cv2.magnitude(gx, gy)
    spectrum = np.fft.fft2(gradient_magnitude)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    total_energy = float(power.sum())
    if not np.isfinite(total_energy) or total_energy <= np.finfo(np.float64).eps:
        return 0.0
    high_pass = _gaussian_high_pass(image.shape[0], float(cutoff_sigma))
    ratio = float(np.sum(high_pass * high_pass * power) / total_energy)
    return float(np.clip(ratio, 0.0, 1.0))


def spectral_score(
    prepared: PreparedCMaxWindow,
    velocity_camera: np.ndarray,
    cutoff_sigma: float = 30.0,
    size: int = SIZE,
) -> tuple[float, float]:
    velocity = np.asarray(velocity_camera, dtype=np.float64)
    if velocity.shape != (3,) or not np.all(np.isfinite(velocity)):
        raise ValueError("velocity_camera must be a finite three-vector")
    if prepared.used_event_count == 0:
        return 0.0, 0.0
    translational_u = (
        -prepared.focal * velocity[0] + prepared.xc * velocity[2]
    ) / prepared.depth
    translational_v = (
        -prepared.focal * velocity[1] + prepared.yc * velocity[2]
    ) / prepared.depth
    warped_x = prepared.ex - (translational_u + prepared.rotational_u) * prepared.dt
    warped_y = prepared.ey - (translational_v + prepared.rotational_v) * prepared.dt
    iwe, valid_fraction = _bilinear_iwe(warped_x, warped_y, size=int(size))
    return high_frequency_energy_ratio(iwe, cutoff_sigma), valid_fraction


def _neutral_jacobian_diagnostics() -> WarpJacobianDiagnostics:
    return WarpJacobianDiagnostics(
        min_determinant=1.0,
        p05_determinant=1.0,
        median_determinant=1.0,
        max_determinant=1.0,
        min_absolute_determinant=1.0,
        contraction_fraction=0.0,
        fold_fraction=0.0,
        mean_penalty=0.0,
        max_penalty=0.0,
    )


def warp_jacobian_diagnostics(
    prepared: PreparedCMaxWindow,
    velocity_camera: np.ndarray,
    grid_size: int = 9,
    time_samples: int = 5,
    contraction_margin: float = 1.0,
    fold_penalty: float = 1.0,
    determinant_epsilon: float = 1e-8,
    size: int = SIZE,
) -> WarpJacobianDiagnostics:
    """Measure contraction and folding of the ELOPE motion-field warp.

    Shiba, Aoki, and Gallego penalize the integrated rate of area contraction
    for low-DOF homographic warps.  ELOPE uses a different first-order warp
    with range/attitude planar depth, so this function evaluates the Jacobian
    determinant of that actual warp on a fixed space-time grid.  The grid is
    independent of event locations, preventing sparse or clustered events
    from hiding a globally collapsing motion hypothesis.

    The soft penalty is ``max(0, -log(|det J|) - margin)`` plus an explicit
    orientation-fold term.  The default margin of one follows the paper's
    4-DOF barrier margin and activates only after substantial area shrinkage.
    """
    velocity = np.asarray(velocity_camera, dtype=np.float64)
    if velocity.shape != (3,) or not np.all(np.isfinite(velocity)):
        raise ValueError("velocity_camera must be a finite three-vector")
    spatial_count = int(grid_size)
    temporal_count = int(time_samples)
    sensor_size = int(size)
    if spatial_count < 3:
        raise ValueError("grid_size must be at least three")
    if temporal_count < 2:
        raise ValueError("time_samples must be at least two")
    if sensor_size < 2:
        raise ValueError("size must be at least two")
    margin = float(contraction_margin)
    fold_cost = float(fold_penalty)
    epsilon = float(determinant_epsilon)
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError("contraction_margin must be finite and non-negative")
    if not np.isfinite(fold_cost) or fold_cost < 0.0:
        raise ValueError("fold_penalty must be finite and non-negative")
    if not np.isfinite(epsilon) or epsilon <= 0.0 or epsilon >= 1.0:
        raise ValueError("determinant_epsilon must be finite and in (0, 1)")
    half_window = float(prepared.half_window_sec)
    if not np.isfinite(half_window) or half_window < 0.0:
        raise ValueError("prepared half_window_sec must be finite and non-negative")

    center = (sensor_size - 1) / 2.0
    coordinates = np.linspace(-center, center, spatial_count, dtype=np.float64)
    yc, xc = np.meshgrid(coordinates, coordinates, indexing="ij")

    if (
        prepared.plane_normal_camera is not None
        and prepared.range_center is not None
    ):
        normal = np.asarray(prepared.plane_normal_camera, dtype=np.float64)
        rho = float(prepared.range_center)
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError("plane_normal_camera must be a finite three-vector")
        if not np.isfinite(rho) or rho <= 0.0:
            raise ValueError("range_center must be finite and positive")
        depth = _planar_depth(rho, normal, xc, yc, prepared.focal)
    else:
        finite_depth = np.asarray(prepared.depth, dtype=np.float64)
        finite_depth = finite_depth[np.isfinite(finite_depth) & (finite_depth > 0.0)]
        reference_depth = float(np.median(finite_depth)) if finite_depth.size else 1.0
        depth = np.full(xc.shape, reference_depth, dtype=np.float64)

    if prepared.body_rates is None:
        p, q, r = np.zeros(3, dtype=np.float64)
    else:
        rates = np.asarray(prepared.body_rates, dtype=np.float64)
        if rates.shape != (3,) or not np.all(np.isfinite(rates)):
            raise ValueError("body_rates must be a finite three-vector")
        p, q, r = rates

    translational_u = (-prepared.focal * velocity[0] + xc * velocity[2]) / depth
    translational_v = (-prepared.focal * velocity[1] + yc * velocity[2]) / depth
    rotational_u = (
        xc * yc / prepared.focal * p
        - (prepared.focal + xc * xc / prepared.focal) * q
        + yc * r
    )
    rotational_v = (
        (prepared.focal + yc * yc / prepared.focal) * p
        - xc * yc / prepared.focal * q
        - xc * r
    )
    flow_u = translational_u + rotational_u
    flow_v = translational_v + rotational_v
    du_dy, du_dx = np.gradient(
        flow_u, coordinates, coordinates, edge_order=2
    )
    dv_dy, dv_dx = np.gradient(
        flow_v, coordinates, coordinates, edge_order=2
    )

    linear_coefficient = -(du_dx + dv_dy)
    quadratic_coefficient = du_dx * dv_dy - du_dy * dv_dx
    time_offsets = np.linspace(
        -half_window, half_window, temporal_count, dtype=np.float64
    )
    dt = time_offsets[:, None, None]
    determinants = (
        1.0
        + dt * linear_coefficient
        + dt * dt * quadratic_coefficient
    )
    if not np.all(np.isfinite(determinants)):
        raise ValueError("warp Jacobian contains non-finite determinants")

    coefficient_epsilon = 1e-12
    has_quadratic = np.abs(quadratic_coefficient) > coefficient_epsilon
    has_linear = np.abs(linear_coefficient) > coefficient_epsilon
    discriminant = (
        linear_coefficient * linear_coefficient
        - 4.0 * quadratic_coefficient
    )
    real_quadratic = has_quadratic & (discriminant >= 0.0)
    sqrt_discriminant = np.sqrt(np.maximum(discriminant, 0.0))
    safe_quadratic = np.where(has_quadratic, quadratic_coefficient, 1.0)
    root_minus = (
        -linear_coefficient - sqrt_discriminant
    ) / (2.0 * safe_quadratic)
    root_plus = (
        -linear_coefficient + sqrt_discriminant
    ) / (2.0 * safe_quadratic)
    linear_root = -1.0 / np.where(has_linear, linear_coefficient, 1.0)
    root_in_window = (
        real_quadratic
        & (
            ((root_minus >= -half_window) & (root_minus <= half_window))
            | ((root_plus >= -half_window) & (root_plus <= half_window))
        )
    ) | (
        (~has_quadratic)
        & has_linear
        & (linear_root >= -half_window)
        & (linear_root <= half_window)
    )

    endpoint_minus = (
        1.0
        - half_window * linear_coefficient
        + half_window * half_window * quadratic_coefficient
    )
    endpoint_plus = (
        1.0
        + half_window * linear_coefficient
        + half_window * half_window * quadratic_coefficient
    )
    continuous_minimum = np.minimum(1.0, np.minimum(endpoint_minus, endpoint_plus))
    continuous_maximum = np.maximum(1.0, np.maximum(endpoint_minus, endpoint_plus))
    vertex_time = -linear_coefficient / np.where(
        has_quadratic, 2.0 * quadratic_coefficient, 1.0
    )
    vertex_in_window = (
        has_quadratic
        & (vertex_time >= -half_window)
        & (vertex_time <= half_window)
    )
    vertex_determinant = (
        1.0
        + vertex_time * linear_coefficient
        + vertex_time * vertex_time * quadratic_coefficient
    )
    continuous_minimum = np.where(
        vertex_in_window & (quadratic_coefficient > 0.0),
        np.minimum(continuous_minimum, vertex_determinant),
        continuous_minimum,
    )
    continuous_maximum = np.where(
        vertex_in_window & (quadratic_coefficient < 0.0),
        np.maximum(continuous_maximum, vertex_determinant),
        continuous_maximum,
    )
    continuous_min_absolute = np.minimum(
        1.0, np.minimum(np.abs(endpoint_minus), np.abs(endpoint_plus))
    )
    continuous_min_absolute = np.where(
        vertex_in_window,
        np.minimum(continuous_min_absolute, np.abs(vertex_determinant)),
        continuous_min_absolute,
    )
    continuous_min_absolute = np.where(
        root_in_window, 0.0, continuous_min_absolute
    )

    absolute = np.abs(determinants)
    log_contraction = -np.log(np.clip(absolute, epsilon, None))
    contraction = (determinants > 0.0) & (log_contraction > margin)
    folded_or_singular = np.any(determinants <= 0.0, axis=0) | root_in_window
    excess_contraction = np.maximum(log_contraction - margin, 0.0)
    fold_fraction = float(np.mean(folded_or_singular))
    mean_penalty = float(np.mean(excess_contraction) + fold_cost * fold_fraction)
    max_penalty = float(np.max(excess_contraction))
    if np.any(folded_or_singular):
        max_penalty += fold_cost
    return WarpJacobianDiagnostics(
        min_determinant=float(np.min(continuous_minimum)),
        p05_determinant=float(np.quantile(determinants, 0.05)),
        median_determinant=float(np.median(determinants)),
        max_determinant=float(np.max(continuous_maximum)),
        min_absolute_determinant=float(np.min(continuous_min_absolute)),
        contraction_fraction=float(np.mean(contraction)),
        fold_fraction=fold_fraction,
        mean_penalty=mean_penalty,
        max_penalty=max_penalty,
    )


def regularized_spectral_score(
    prepared: PreparedCMaxWindow,
    velocity_camera: np.ndarray,
    collapse_weight: float,
    cutoff_sigma: float = 30.0,
    contraction_margin: float = 1.0,
    jacobian_grid_size: int = 9,
    jacobian_time_samples: int = 5,
    fold_penalty: float = 1.0,
    size: int = SIZE,
) -> RegularizedSpectralEvaluation:
    """Return spectral fidelity minus a geometric anti-collapse penalty."""
    weight = float(collapse_weight)
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("collapse_weight must be finite and non-negative")
    raw_score, valid_fraction = spectral_score(
        prepared, velocity_camera, cutoff_sigma=cutoff_sigma, size=size
    )
    jacobian = warp_jacobian_diagnostics(
        prepared,
        velocity_camera,
        grid_size=jacobian_grid_size,
        time_samples=jacobian_time_samples,
        contraction_margin=contraction_margin,
        fold_penalty=fold_penalty,
        size=size,
    )
    objective = raw_score - weight * jacobian.mean_penalty
    return RegularizedSpectralEvaluation(
        objective=float(objective),
        spectral_score=float(raw_score),
        valid_fraction=float(valid_fraction),
        collapse_penalty=jacobian.mean_penalty,
        jacobian=jacobian,
    )


def estimate_velocity_local(
    prepared: PreparedCMaxWindow,
    init_v: np.ndarray,
    step_xy: float = 20.0,
    step_z: float = 15.0,
    cutoff_sigma: float = 30.0,
    search_passes: int = 1,
    min_usable_events: int = 32,
    collapse_weight: float = 0.0,
    contraction_margin: float = 1.0,
    jacobian_grid_size: int = 9,
    jacobian_time_samples: int = 5,
    fold_penalty: float = 1.0,
) -> SpectralCMaxEstimate:
    seed = np.asarray(init_v, dtype=np.float64)
    if seed.shape != (3,) or not np.all(np.isfinite(seed)):
        raise ValueError("init_v must be a finite three-vector")
    if not np.isfinite(step_xy) or step_xy <= 0.0:
        raise ValueError("step_xy must be finite and positive")
    if not np.isfinite(step_z) or step_z <= 0.0:
        raise ValueError("step_z must be finite and positive")
    if int(search_passes) < 1:
        raise ValueError("search_passes must be positive")
    if int(min_usable_events) < 1:
        raise ValueError("min_usable_events must be positive")
    weight = float(collapse_weight)
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("collapse_weight must be finite and non-negative")
    if not np.isfinite(contraction_margin) or contraction_margin < 0.0:
        raise ValueError("contraction_margin must be finite and non-negative")
    if int(jacobian_grid_size) < 3:
        raise ValueError("jacobian_grid_size must be at least three")
    if int(jacobian_time_samples) < 2:
        raise ValueError("jacobian_time_samples must be at least two")
    if not np.isfinite(fold_penalty) or fold_penalty < 0.0:
        raise ValueError("fold_penalty must be finite and non-negative")

    if prepared.used_event_count < int(min_usable_events):
        return SpectralCMaxEstimate(
            velocity_camera=seed.copy(),
            seed_score=0.0,
            final_score=0.0,
            axis_gradient=np.zeros(3, dtype=np.float64),
            axis_curvature=np.zeros(3, dtype=np.float64),
            valid_fraction=0.0,
            half_window_sec=prepared.half_window_sec,
            raw_event_count=prepared.raw_event_count,
            used_event_count=prepared.used_event_count,
            seed_objective=0.0,
            final_objective=0.0,
            collapse_penalty=0.0,
            min_jacobian_determinant=1.0,
            fold_fraction=0.0,
        )

    neutral_jacobian = _neutral_jacobian_diagnostics()

    def evaluate(candidate: np.ndarray) -> RegularizedSpectralEvaluation:
        if weight == 0.0:
            raw_score, valid_fraction = spectral_score(
                prepared, candidate, cutoff_sigma=cutoff_sigma
            )
            return RegularizedSpectralEvaluation(
                objective=float(raw_score),
                spectral_score=float(raw_score),
                valid_fraction=float(valid_fraction),
                collapse_penalty=0.0,
                jacobian=neutral_jacobian,
            )
        return regularized_spectral_score(
            prepared,
            candidate,
            collapse_weight=weight,
            cutoff_sigma=cutoff_sigma,
            contraction_margin=contraction_margin,
            jacobian_grid_size=jacobian_grid_size,
            jacobian_time_samples=jacobian_time_samples,
            fold_penalty=fold_penalty,
        )

    current = seed.copy()
    current_evaluation = evaluate(current)
    seed_score = current_evaluation.spectral_score
    seed_objective = current_evaluation.objective
    gradients = np.zeros(3, dtype=np.float64)
    curvatures = np.zeros(3, dtype=np.float64)

    for pass_index in range(int(search_passes)):
        pass_scale = 2.0 ** pass_index
        for axis in range(3):
            step = (step_xy if axis < 2 else step_z) / pass_scale
            minus = current.copy()
            plus = current.copy()
            minus[axis] -= step
            plus[axis] += step
            minus_evaluation = evaluate(minus)
            plus_evaluation = evaluate(plus)
            gradient = (
                plus_evaluation.objective - minus_evaluation.objective
            ) / (2.0 * step)
            curvature = (
                plus_evaluation.objective
                - 2.0 * current_evaluation.objective
                + minus_evaluation.objective
            ) / (step * step)
            gradients[axis] = gradient
            curvatures[axis] = curvature

            candidates = [
                (current_evaluation, current),
                (minus_evaluation, minus),
                (plus_evaluation, plus),
            ]
            if curvature < -1e-12:
                offset = float(np.clip(-gradient / curvature, -step, step))
                vertex = current.copy()
                vertex[axis] += offset
                vertex_evaluation = evaluate(vertex)
                candidates.append((vertex_evaluation, vertex))
            current_evaluation, current = max(
                candidates,
                key=lambda item: (
                    item[0].objective,
                    item[0].valid_fraction,
                ),
            )

    return SpectralCMaxEstimate(
        velocity_camera=current.copy(),
        seed_score=float(seed_score),
        final_score=float(current_evaluation.spectral_score),
        axis_gradient=gradients,
        axis_curvature=curvatures,
        valid_fraction=float(current_evaluation.valid_fraction),
        half_window_sec=prepared.half_window_sec,
        raw_event_count=prepared.raw_event_count,
        used_event_count=prepared.used_event_count,
        seed_objective=float(seed_objective),
        final_objective=float(current_evaluation.objective),
        collapse_penalty=float(current_evaluation.collapse_penalty),
        min_jacobian_determinant=float(
            current_evaluation.jacobian.min_determinant
        ),
        fold_fraction=float(current_evaluation.jacobian.fold_fraction),
    )


def build_adaptive_spectral_cmax_features(
    seq,
    initial_velocity_world: np.ndarray,
    min_half_window_sec: float = 0.1,
    max_half_window_sec: float = 0.5,
    min_events: int = 7000,
    max_events: int = 12000,
    cutoff_sigma: float = 30.0,
    step_xy: float = 20.0,
    step_z: float = 15.0,
    search_passes: int = 1,
) -> np.ndarray:
    """Build 21 local CMax estimate and confidence features per timestamp."""
    initial_world = np.asarray(initial_velocity_world, dtype=np.float64)
    expected_shape = (len(seq.timestamps_sec), 3)
    if initial_world.shape != expected_shape or not np.all(np.isfinite(initial_world)):
        raise ValueError(
            f"initial_velocity_world must have finite shape {expected_shape}"
        )
    output = np.zeros((len(seq.timestamps_sec), 21), dtype=np.float64)

    for idx in range(len(seq.timestamps_sec)):
        prepared = prepare_cmax_window(
            seq,
            idx,
            min_half_window_sec=min_half_window_sec,
            max_half_window_sec=max_half_window_sec,
            min_events=min_events,
            max_events=max_events,
        )
        seed_camera = prepared.camera_to_world.T @ initial_world[idx]
        estimate = estimate_velocity_local(
            prepared,
            seed_camera,
            step_xy=step_xy,
            step_z=step_z,
            cutoff_sigma=cutoff_sigma,
            search_passes=search_passes,
        )
        estimated_world = prepared.camera_to_world @ estimate.velocity_camera
        raw_count = estimate.raw_event_count
        used_count = estimate.used_event_count
        retention = float(used_count / raw_count) if raw_count > 0 else 0.0
        support = float(min(raw_count / int(min_events), 1.0))
        output[idx] = np.concatenate(
            [
                estimated_world,
                estimated_world - initial_world[idx],
                np.array(
                    [
                        estimate.seed_score,
                        estimate.final_score,
                        estimate.final_score - estimate.seed_score,
                    ]
                ),
                estimate.axis_gradient,
                estimate.axis_curvature,
                np.array(
                    [
                        estimate.half_window_sec,
                        np.log1p(raw_count),
                        np.log1p(used_count),
                        retention,
                        support,
                        estimate.valid_fraction,
                    ]
                ),
            ]
        )
    return output


def estimate_velocity(
    seq,
    idx: int,
    init_v: np.ndarray | None = None,
    window_sec: float = 0.05,
    min_events: int = 200,
    grid_half: float = 50.0,
    grid_steps: int = 5,
    refine_steps: int = 3,
) -> np.ndarray | None:
    """Backward-compatible single-point frequency-domain CMax estimate."""
    del grid_steps
    prepared = prepare_cmax_window(
        seq,
        idx,
        min_half_window_sec=window_sec,
        max_half_window_sec=window_sec,
        min_events=min_events,
        max_events=max(12000, int(min_events)),
    )
    if prepared.raw_event_count < int(min_events):
        return None
    seed = (
        np.array([0.0, 0.0, 30.0], dtype=np.float64)
        if init_v is None
        else np.asarray(init_v, dtype=np.float64)
    )
    estimate = estimate_velocity_local(
        prepared,
        seed,
        step_xy=grid_half,
        step_z=0.7 * grid_half,
        search_passes=max(1, int(refine_steps)),
        min_usable_events=min_events,
    )
    return estimate.velocity_camera
