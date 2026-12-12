"""Differentiable frequency-domain CMax solver (SOMIS-LAB reproduction).

This module implements the winning ELOPE pipeline as a differentiable torch
pipeline: adaptive event windows (reused from ``contrast_maximization``),
an Adam-optimized spectral energy objective with zero-normalized composite
regularization (eq. 3 of the competition paper), and dynamic one-step
smoothing (eq. 4).  Unlike the coordinate-search ``estimate_velocity_local``,
the objective is optimized continuously in the three-axis camera velocity,
which matches the champion's Adam(lr=10, max 200 iters) recipe.

The module is fully differentiable (autograd flows through the bilinear IWE
splat, Sobel magnitude and FFT energy ratio), so the spectral objective can be
minimized with respect to the candidate velocity.  All building blocks are
exposed as pure functions for unit testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from src.models.contrast_maximization import PreparedCMaxWindow

SIZE = 200


@dataclass(frozen=True)
class TorchCMaxWindow:
    ex: torch.Tensor
    ey: torch.Tensor
    dt: torch.Tensor
    xc: torch.Tensor
    yc: torch.Tensor
    depth: torch.Tensor
    rotational_u: torch.Tensor
    rotational_v: torch.Tensor
    camera_to_world: torch.Tensor
    focal: float
    half_window_sec: float
    raw_event_count: int
    used_event_count: int


@dataclass
class OptimizeResult:
    v_camera: np.ndarray
    j_anchor: float
    j_init: float
    j_final: float
    iterations_used: int
    converged: bool
    valid_fraction: float
    objective_history: list[float] = field(default_factory=list)
    seed_fallback: bool = False


def window_to_torch(
    prepared: PreparedCMaxWindow,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> TorchCMaxWindow:
    """Convert a numpy ``PreparedCMaxWindow`` into differentiable tensors."""
    as_tensor = lambda values: torch.as_tensor(
        np.asarray(values, dtype=np.float64), dtype=dtype, device=device
    )
    return TorchCMaxWindow(
        ex=as_tensor(prepared.ex),
        ey=as_tensor(prepared.ey),
        dt=as_tensor(prepared.dt),
        xc=as_tensor(prepared.xc),
        yc=as_tensor(prepared.yc),
        depth=as_tensor(prepared.depth),
        rotational_u=as_tensor(prepared.rotational_u),
        rotational_v=as_tensor(prepared.rotational_v),
        camera_to_world=as_tensor(prepared.camera_to_world),
        focal=float(prepared.focal),
        half_window_sec=float(prepared.half_window_sec),
        raw_event_count=int(prepared.raw_event_count),
        used_event_count=int(prepared.used_event_count),
    )


@lru_cache(maxsize=32)
def _gaussian_high_pass_cached(
    size: int, cutoff_sigma: float, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    frequency = torch.fft.fftfreq(int(size), device=device, dtype=dtype) * int(size)
    fy, fx = torch.meshgrid(frequency, frequency, indexing="ij")
    radius_squared = fx * fx + fy * fy
    high_pass = 1.0 - torch.exp(
        -radius_squared / (2.0 * float(cutoff_sigma) * float(cutoff_sigma))
    )
    high_pass[0, 0] = 0.0
    return high_pass


def gaussian_high_pass_torch(
    size: int, cutoff_sigma: float, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """High-pass frequency mask identical to ``_gaussian_high_pass``."""
    if int(size) < 2:
        raise ValueError("size must be at least two")
    if not np.isfinite(cutoff_sigma) or cutoff_sigma <= 0.0:
        raise ValueError("cutoff_sigma must be finite and positive")
    return _gaussian_high_pass_cached(
        int(size), float(cutoff_sigma), device, dtype
    )


def bilinear_iwe_torch(
    warped_x: torch.Tensor,
    warped_y: torch.Tensor,
    *,
    size: int = SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable bilinear splat matching numpy ``_bilinear_iwe``.

    Returns ``(image, valid_fraction)`` where ``valid_fraction`` is the mean
    of the in-bounds mask.  ``floor().long()`` cuts the index gradient, so
    gradients flow back only through ``dx = x - x0`` / ``dy = y - y0``; the
    ``index_add`` scatter accumulates the bilinear weights.
    """
    if warped_x.shape != warped_y.shape or warped_x.ndim != 1:
        raise ValueError("warped coordinates must be one-dimensional with equal shape")
    image = torch.zeros(
        int(size) * int(size), dtype=warped_x.dtype, device=warped_x.device
    )
    valid = (
        torch.isfinite(warped_x)
        & torch.isfinite(warped_y)
        & (warped_x >= 0.0)
        & (warped_x <= size - 1)
        & (warped_y >= 0.0)
        & (warped_y <= size - 1)
    )
    valid_fraction = valid.to(warped_x.dtype).mean()
    if not valid.any():
        return image.view(int(size), int(size)), valid_fraction
    x = warped_x[valid]
    y = warped_y[valid]
    x0 = torch.floor(x).long()
    y0 = torch.floor(y).long()
    size_minus_one = torch.tensor(size - 1, device=x.device)
    x1 = torch.minimum(x0 + 1, size_minus_one)
    y1 = torch.minimum(y0 + 1, size_minus_one)
    dx = x - x0.to(x.dtype)
    dy = y - y0.to(y.dtype)

    # Functional index_add (non in-place) keeps a clean autograd path through
    # the four bilinear contributions to each pixel.
    image = image.index_add(0, y0 * size + x0, (1.0 - dx) * (1.0 - dy))
    image = image.index_add(0, y0 * size + x1, dx * (1.0 - dy))
    image = image.index_add(0, y1 * size + x0, (1.0 - dx) * dy)
    image = image.index_add(0, y1 * size + x1, dx * dy)
    return image.view(int(size), int(size)), valid_fraction


def sobel_diwe_torch(image: torch.Tensor) -> torch.Tensor:
    """Sobel gradient magnitude ``|grad I|`` with reflect-101 boundaries."""
    if image.ndim != 2:
        raise ValueError("image must be two-dimensional")
    dtype = image.dtype
    device = image.device
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                      dtype=dtype, device=device)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                      dtype=dtype, device=device)
    padded = F.pad(image[None, None], (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, kx[None, None])[0, 0]
    gy = F.conv2d(padded, ky[None, None])[0, 0]
    # A positive offset keeps the sqrt gradient finite at zero-magnitude pixels
    # (d sqrt(x)/dx = 0.5/sqrt(x) would otherwise turn 0*inf into NaN).
    safety = torch.finfo(image.dtype).eps
    return torch.sqrt(gx * gx + gy * gy + safety)


def warp_camera_flow(
    win: TorchCMaxWindow, v_camera: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp event coordinates to the reference frame for a camera velocity."""
    if v_camera.shape != (3,) or not torch.isfinite(v_camera).all():
        raise ValueError("v_camera must be a finite three-vector")
    vx, vy, vz = v_camera[0], v_camera[1], v_camera[2]
    translational_u = (-win.focal * vx + win.xc * vz) / win.depth
    translational_v = (-win.focal * vy + win.yc * vz) / win.depth
    warped_x = win.ex - (translational_u + win.rotational_u) * win.dt
    warped_y = win.ey - (translational_v + win.rotational_v) * win.dt
    return warped_x, warped_y


def spectral_energy_torch(
    win: TorchCMaxWindow,
    v_camera: torch.Tensor,
    *,
    high_pass: torch.Tensor,
    size: int = SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """High-frequency energy ratio J(v) in [0, 1] plus valid fraction."""
    warped_x, warped_y = warp_camera_flow(win, v_camera)
    iwe, valid_fraction = bilinear_iwe_torch(warped_x, warped_y, size=size)
    diwe = sobel_diwe_torch(iwe)
    spectrum = torch.fft.fft2(diwe)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    total_energy = power.sum()
    if total_energy <= torch.finfo(diwe.dtype).eps:
        return torch.zeros((), dtype=diwe.dtype, device=diwe.device), valid_fraction
    ratio = (high_pass * high_pass * power).sum() / total_energy
    return torch.clamp(ratio, 0.0, 1.0), valid_fraction


def zero_normalized_objective(
    v_camera: torch.Tensor,
    win: TorchCMaxWindow,
    anchor_camera: torch.Tensor,
    j_anchor: float,
    *,
    lam: float = 0.125,
    eps: float = 0.1,
    reg_norm: str = "l2",
    high_pass: torch.Tensor,
    size: int = SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-normalized composite objective (paper eq. 3).

    ``L = (J_anchor - J) / (J + 1/(lam*|v-anchor| + eps))``.  Minimizing L
    both raises the spectral score and penalizes large jumps from the previous
    estimate (the temporal anchor).  The ``+1e-12`` in the norm keeps the
    gradient finite at ``v == anchor``.
    """
    if reg_norm not in {"l1", "l2"}:
        raise ValueError(f"reg_norm must be 'l1' or 'l2', got {reg_norm}")
    j, valid_fraction = spectral_energy_torch(win, v_camera, high_pass=high_pass, size=size)
    difference = v_camera - anchor_camera
    if reg_norm == "l1":
        delta = torch.sum(torch.abs(difference)) + 1e-12
    else:
        delta = torch.sqrt(torch.sum(difference * difference) + 1e-12)
    j_anchor_t = torch.as_tensor(j_anchor, dtype=j.dtype, device=j.device)
    denominator = j + 1.0 / (lam * delta + eps)
    objective = (j_anchor_t - j) / denominator
    return objective, j, valid_fraction


def optimize_velocity_torch(
    win: TorchCMaxWindow,
    init_v_camera: np.ndarray | torch.Tensor,
    anchor_v_camera: np.ndarray | torch.Tensor,
    *,
    lr: float = 10.0,
    max_iter: int = 200,
    conv_tol: float = 1e-8,
    patience: int = 2,
    lam: float = 0.125,
    eps: float = 0.1,
    reg_norm: str = "l2",
    cutoff_sigma: float = 30.0,
    size: int = SIZE,
    velocity_clip: float = 0.0,
    min_valid_fraction: float = 0.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> OptimizeResult:
    """Adam-optimize the camera velocity against the spectral objective.

    The anchor velocity is the temporal regularization reference (the previous
    timestamp estimate); the init velocity is the warm start.  The optimizer
    runs at most ``max_iter`` steps and stops early on convergence tolerance
    (``patience`` consecutive objective changes below ``conv_tol``) or when the
    warp valid fraction drops below ``min_valid_fraction``.  The best objective
    iterate is returned; a non-finite gradient falls back to the anchor.
    """
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be finite and positive")
    if int(max_iter) < 1:
        raise ValueError("max_iter must be positive")
    if not np.isfinite(conv_tol) or conv_tol < 0.0:
        raise ValueError("conv_tol must be finite and non-negative")
    if int(patience) < 1:
        raise ValueError("patience must be positive")
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError("lam must be finite and non-negative")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    if not np.isfinite(velocity_clip) or velocity_clip < 0.0:
        raise ValueError("velocity_clip must be finite and non-negative")
    if not np.isfinite(min_valid_fraction) or min_valid_fraction < 0.0:
        raise ValueError("min_valid_fraction must be finite and non-negative")

    device = device or win.ex.device
    high_pass = gaussian_high_pass_torch(size, cutoff_sigma, device=device, dtype=dtype)
    anchor = torch.as_tensor(
        np.asarray(anchor_v_camera, dtype=np.float64), dtype=dtype, device=device
    )
    init = torch.as_tensor(
        np.asarray(init_v_camera, dtype=np.float64), dtype=dtype, device=device
    )
    if anchor.shape != (3,) or init.shape != (3,) or not torch.isfinite(anchor).all() \
            or not torch.isfinite(init).all():
        raise ValueError("init and anchor velocities must be finite three-vectors")

    with torch.no_grad():
        j_anchor = float(spectral_energy_torch(win, anchor, high_pass=high_pass, size=size)[0])
    v = init.clone().requires_grad_(True)
    with torch.no_grad():
        j_init = float(spectral_energy_torch(win, v, high_pass=high_pass, size=size)[0])

    optimizer = torch.optim.Adam([v], lr=lr)
    best_objective = float("inf")
    best_v = v.detach().clone()
    history: list[float] = []
    previous_objective: float | None = None
    stale = 0
    iterations_used = 0
    converged = False
    valid_fraction_value = 0.0

    for iteration in range(int(max_iter)):
        iterations_used = iteration + 1
        optimizer.zero_grad()
        objective, _j, valid_fraction = zero_normalized_objective(
            v,
            win,
            anchor,
            j_anchor,
            lam=lam,
            eps=eps,
            reg_norm=reg_norm,
            high_pass=high_pass,
            size=size,
        )
        objective.backward()
        if not torch.isfinite(v.grad).all():
            return OptimizeResult(
                v_camera=np.asarray(anchor_v_camera, dtype=np.float64).copy(),
                j_anchor=j_anchor,
                j_init=j_init,
                j_final=j_anchor,
                iterations_used=iterations_used,
                converged=False,
                valid_fraction=float(valid_fraction_value),
                objective_history=history,
                seed_fallback=True,
            )
        # Record the objective value for the current v before stepping, so the
        # best-iterate bookkeeping always matches the velocity that produced it.
        objective_value = float(objective.detach())
        history.append(objective_value)
        if objective_value < best_objective:
            best_objective = objective_value
            best_v = v.detach().clone()
        if previous_objective is not None and abs(objective_value - previous_objective) < conv_tol:
            stale += 1
            if stale >= int(patience):
                converged = True
                break
        else:
            stale = 0
        previous_objective = objective_value
        valid_fraction_value = float(valid_fraction)
        if valid_fraction_value < min_valid_fraction:
            converged = True
            break
        optimizer.step()
        if velocity_clip > 0.0:
            with torch.no_grad():
                v.clamp_(-velocity_clip, velocity_clip)

    with torch.no_grad():
        j_final = float(spectral_energy_torch(win, best_v, high_pass=high_pass, size=size)[0])
    return OptimizeResult(
        v_camera=best_v.detach().cpu().numpy(),
        j_anchor=j_anchor,
        j_init=j_init,
        j_final=j_final,
        iterations_used=iterations_used,
        converged=converged,
        valid_fraction=valid_fraction_value,
        objective_history=history,
        seed_fallback=False,
    )


def dynamic_smooth_weights(
    delta_mag: float,
    *,
    threshold: float = 20.0,
    alpha_lo: float = 0.0,
    alpha_max: float = 0.8,
) -> tuple[float, float]:
    """Return ``(alpha0, alpha1)`` for the dynamic one-step smoother (eq. 4).

    Small velocity changes get strongly smoothed (alpha0 -> alpha_lo, trust the
    history); changes at or above ``threshold`` (a genuine maneuver) get the
    current estimate weighted up to ``alpha_max`` (capped at 0.8 per the paper).
    """
    if not np.isfinite(delta_mag) or delta_mag < 0.0:
        raise ValueError("delta_mag must be finite and non-negative")
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be finite and positive")
    if not np.isfinite(alpha_lo) or not np.isfinite(alpha_max):
        raise ValueError("alpha bounds must be finite")
    if not 0.0 <= alpha_lo <= alpha_max <= 0.8:
        raise ValueError("require 0 <= alpha_lo <= alpha_max <= 0.8")
    t = float(np.clip(delta_mag / threshold, 0.0, 1.0))
    alpha0 = float(alpha_lo + (alpha_max - alpha_lo) * t)
    alpha1 = 1.0 - alpha0
    return alpha0, alpha1


def solve_sequence_torch(
    windows: list[TorchCMaxWindow],
    seed_world: np.ndarray,
    *,
    lr: float = 10.0,
    max_iter: int = 200,
    conv_tol: float = 1e-8,
    patience: int = 2,
    lam: float = 0.125,
    eps: float = 0.1,
    reg_norm: str = "l2",
    cutoff_sigma: float = 30.0,
    size: int = SIZE,
    velocity_clip: float = 0.0,
    min_valid_fraction: float = 0.0,
    smooth_threshold: float = 20.0,
    smooth_alpha_lo: float = 0.0,
    smooth_alpha_max: float = 0.8,
    anchor_mode: str = "prev_raw",
    warm_start_mode: str = "prev_raw",
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> dict:
    """Solve a whole sequence sequentially with temporal anchoring.

    Each timestamp is optimized independently, anchored to the previous
    estimate (paper eq. 3), then filtered by the dynamic one-step smoother
    (paper eq. 4).  Returns world-frame raw and smoothed velocities plus per
    timestamp diagnostics.
    """
    if not windows:
        raise ValueError("windows must not be empty")
    if anchor_mode not in {"prev_raw", "prev_smooth", "prior"}:
        raise ValueError("anchor_mode must be 'prev_raw', 'prev_smooth' or 'prior'")
    if warm_start_mode not in {"prev_raw", "prev_smooth", "prior"}:
        raise ValueError("warm_start_mode must be 'prev_raw', 'prev_smooth' or 'prior'")
    seed = np.asarray(seed_world, dtype=np.float64)
    if seed.ndim != 2 or seed.shape[1] != 3 or seed.shape[0] != len(windows):
        raise ValueError(
            f"seed_world must have shape ({len(windows)}, 3), got {seed.shape}"
        )
    if not np.all(np.isfinite(seed)):
        raise ValueError("seed_world contains non-finite values")

    device = device or (windows[0].ex.device if windows else torch.device("cpu"))
    count = len(windows)
    raw_world = np.zeros((count, 3), dtype=np.float64)
    smoothed_world = np.zeros((count, 3), dtype=np.float64)
    camera_to_world = np.zeros((count, 3, 3), dtype=np.float64)
    per_point: list[dict] = []
    previous_raw_world: np.ndarray | None = None
    previous_smooth_world: np.ndarray | None = None

    for index, window in enumerate(windows):
        rotation = window.camera_to_world.detach().cpu().numpy()
        camera_to_world[index] = rotation
        if anchor_mode == "prior":
            anchor_world = seed[index]
        elif index == 0:
            anchor_world = seed[0]
        else:
            anchor_world = (
                previous_smooth_world
                if anchor_mode == "prev_smooth"
                else previous_raw_world
            )
        if warm_start_mode == "prior":
            init_world = seed[index]
        elif index == 0:
            init_world = seed[0]
        else:
            init_world = (
                previous_smooth_world
                if warm_start_mode == "prev_smooth"
                else previous_raw_world
            )
        anchor_camera = rotation.T @ anchor_world
        init_camera = rotation.T @ init_world
        result = optimize_velocity_torch(
            window,
            init_camera,
            anchor_camera,
            lr=lr,
            max_iter=max_iter,
            conv_tol=conv_tol,
            patience=patience,
            lam=lam,
            eps=eps,
            reg_norm=reg_norm,
            cutoff_sigma=cutoff_sigma,
            size=size,
            velocity_clip=velocity_clip,
            min_valid_fraction=min_valid_fraction,
            dtype=dtype,
            device=device,
        )
        velocity_world = rotation @ result.v_camera
        raw_world[index] = velocity_world
        if index == 0 or previous_smooth_world is None:
            smooth_world = velocity_world.copy()
        else:
            delta = float(np.linalg.norm(velocity_world - previous_smooth_world))
            alpha0, alpha1 = dynamic_smooth_weights(
                delta,
                threshold=smooth_threshold,
                alpha_lo=smooth_alpha_lo,
                alpha_max=smooth_alpha_max,
            )
            smooth_world = alpha0 * velocity_world + alpha1 * previous_smooth_world
        smoothed_world[index] = smooth_world
        per_point.append(
            {
                "trajectory_index": index,
                "anchor_world": anchor_world.tolist(),
                "init_world": init_world.tolist(),
                "velocity_camera": result.v_camera.tolist(),
                "velocity_world": velocity_world.tolist(),
                "j_anchor": result.j_anchor,
                "j_init": result.j_init,
                "j_final": result.j_final,
                "iterations_used": result.iterations_used,
                "converged": result.converged,
                "valid_fraction": result.valid_fraction,
                "seed_fallback": result.seed_fallback,
                "smooth_alpha0": float(alpha0) if index > 0 else 1.0,
                "smooth_delta": float(delta) if index > 0 else 0.0,
            }
        )
        previous_raw_world = velocity_world
        previous_smooth_world = smooth_world

    return {
        "raw_world": raw_world,
        "smoothed_world": smoothed_world,
        "camera_to_world": camera_to_world,
        "per_point": per_point,
    }
