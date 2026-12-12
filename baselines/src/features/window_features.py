from __future__ import annotations

import numpy as np

from src.data.io import SequenceData
from src.models.contrast_maximization import build_adaptive_spectral_cmax_features
from src.models.motion_field import _body_to_global, estimate_velocity_sequence


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0


def _centroid_std(
    x: np.ndarray, y: np.ndarray
) -> tuple[float, float, float, float]:
    """Return (x_mean, y_mean, x_std, y_std) for possibly-empty event windows."""
    if x.shape[0] == 0:
        return 0.0, 0.0, 0.0, 0.0
    return float(x.mean()), float(y.mean()), float(x.std()), float(y.std())


def _window_slice(et: np.ndarray, lo: float, hi: float) -> slice:
    start = int(np.searchsorted(et, lo, side="left"))
    stop = int(np.searchsorted(et, hi, side="left"))
    return slice(start, stop)


def _sample_range_meter(range_meter: np.ndarray, t: float) -> tuple[float, float]:
    rt = range_meter[:, 0]
    rd = range_meter[:, 1]
    idx = np.searchsorted(rt, t, side="right") - 1
    if idx < 0:
        return float(rd[0]), float(rt[0])
    if idx >= len(rt):
        return float(rd[-1]), float(rt[-1])
    return float(rd[idx]), float(rt[idx])


def _grid_hist(x: np.ndarray, y: np.ndarray, grid_size: int = 4) -> np.ndarray:
    grid_size = int(grid_size)
    bins = np.linspace(0, 200, grid_size + 1)
    hist, _, _ = np.histogram2d(x, y, bins=[bins, bins])
    hist = hist.astype(np.float64).reshape(-1)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def build_features_for_sequence(
    seq: SequenceData,
    window_sec: float = 0.2,
    n_events: int = 0,
) -> np.ndarray:
    """Build the 37-dim window features.

    With ``n_events > 0`` the window becomes a fixed-event-count slice: for each
    timestamp the window ends at ``t`` and starts at the time of the
    ``n_events``-th preceding event, so the feature distribution is
    density-invariant across sparse and dense sequences (window duration adapts
    automatically).  Otherwise a fixed ``window_sec`` past window is used.
    """
    if not np.isfinite(window_sec) or window_sec <= 0.0:
        raise ValueError(f"window_sec must be finite and positive, got {window_sec}")
    if not isinstance(n_events, (int, np.integer)) or n_events < 0:
        raise ValueError(f"n_events must be a non-negative integer, got {n_events}")
    n_events = int(n_events)

    ts = seq.timestamps_sec
    ex, ey, ep, et = seq.events_x, seq.events_y, seq.events_p, seq.events_t_sec
    out = []
    for t in ts:
        stop = int(np.searchsorted(et, t, side="left"))
        if n_events > 0:
            start = max(0, stop - n_events)
            lo = et[start] if stop - start > 0 else t - window_sec
        else:
            lo = t - window_sec
            start = int(np.searchsorted(et, lo, side="left"))
        xw = ex[start:stop]
        yw = ey[start:stop]
        pw = ep[start:stop]
        tw = et[start:stop]
        n = float(xw.shape[0])
        n_pos = float(np.sum(pw > 0.5))
        n_neg = float(np.sum(pw <= 0.5))
        polarity_ratio = _safe_ratio(n_pos - n_neg, n)
        if n > 0:
            x_mean = float(xw.mean())
            y_mean = float(yw.mean())
            x_std = float(xw.std())
            y_std = float(yw.std())
            t_rel = tw - tw.min()
            t_span = float(t_rel.max()) if t_rel.size else 0.0
            t_q25, t_q50, t_q75 = np.quantile(
                t_rel, [0.25, 0.5, 0.75]
            ).tolist()
        else:
            x_mean = y_mean = x_std = y_std = 0.0
            t_span = t_q25 = t_q50 = t_q75 = 0.0
        window_len = float(t - lo) if n_events > 0 else window_sec
        event_rate = _safe_ratio(n, window_len)
        rm_d, rm_t = _sample_range_meter(seq.range_meter, float(t))
        pose = seq.traj[np.argmin(np.abs(seq.timestamps_sec - t)), 6:12]
        grid = (
            _grid_hist(xw, yw, grid_size=4)
            if n > 0
            else np.zeros(16, dtype=np.float64)
        )
        feat = np.concatenate(
            [
                np.array(
                    [
                        n,
                        n_pos,
                        n_neg,
                        polarity_ratio,
                        x_mean,
                        y_mean,
                        x_std,
                        y_std,
                        t_span,
                        t_q25,
                        t_q50,
                        t_q75,
                        event_rate,
                        rm_d,
                        rm_t,
                    ],
                    dtype=np.float64,
                ),
                pose.astype(np.float64),
                grid.astype(np.float64),
            ]
        )
        out.append(feat)
    return np.vstack(out)


def build_labels_for_sequence(seq: SequenceData) -> np.ndarray:
    return np.asarray(seq.traj[:, 3:6], dtype=np.float64)


def build_voxel_features_for_sequence(
    seq: SequenceData,
    window_sec: float = 0.2,
    n_sub: int = 10,
    grid_size: int = 4,
) -> np.ndarray:
    """Time-resolved event voxel features (signal-validation of raw-event route).

    Splits the window into ``n_sub`` consecutive sub-windows and records the
    spatial event histogram and event count of each. This captures the temporal
    EVOLUTION of the event distribution inside the window, which the aggregate
    window features discard, and is a coarse proxy for the raw event voxel grid
    a spatiotemporal network would consume.
    """
    if not np.isfinite(window_sec) or window_sec <= 0.0:
        raise ValueError(f"window_sec must be finite and positive, got {window_sec}")
    n_sub = int(n_sub)
    grid_size = int(grid_size)
    if n_sub < 1 or grid_size < 1:
        raise ValueError("n_sub and grid_size must be positive")

    ts = seq.timestamps_sec
    et = seq.events_t_sec
    ex, ey = seq.events_x, seq.events_y
    sub_sec = window_sec / n_sub
    n_cells = grid_size * grid_size
    out = []
    for t in ts:
        a0 = int(np.searchsorted(et, t - window_sec, side="left"))
        a1 = int(np.searchsorted(et, t, side="left"))
        feats = np.zeros(n_sub * n_cells + n_sub, dtype=np.float64)
        for k in range(n_sub):
            lo = t - window_sec + k * sub_sec
            hi = lo + sub_sec
            s0 = int(np.searchsorted(et, lo, side="left"))
            s1 = int(np.searchsorted(et, hi, side="left"))
            n_ev = s1 - s0
            feats[n_sub * n_cells + k] = n_ev
            if n_ev > 0:
                hist = _grid_hist(ex[s0:s1], ey[s0:s1], grid_size=grid_size)
                feats[k * n_cells : (k + 1) * n_cells] = hist
        out.append(feats)
    return np.vstack(out)


_SENSOR_SIZE = 200


def _body_to_global_rotation(phi: float, theta: float, psi: float) -> np.ndarray:
    """Body->global rotation from roll/pitch/yaw (ZYX intrinsic, aerospace)."""
    cp, sp = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cs, ss = np.cos(psi), np.sin(psi)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    rz = np.array([[cs, -ss, 0.0], [ss, cs, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _attitude_corrected_altitude(seq: SequenceData) -> np.ndarray:
    """Estimate vertical altitude from slant range and body attitude."""
    slant_range = np.interp(
        seq.timestamps_sec,
        seq.range_meter[:, 0],
        seq.range_meter[:, 1],
    )
    body_z_global_z = np.array(
        [
            _body_to_global_rotation(
                float(phi), float(theta), float(psi)
            )[2, 2]
            for phi, theta, psi in seq.traj[:, 6:9]
        ],
        dtype=np.float64,
    )
    return slant_range * np.abs(body_z_global_z)


def _smooth_altitude_vz(seq: SequenceData, window: int = 15) -> np.ndarray:
    """Smoothed vertical velocity proxy from range and body attitude.

    ``window`` is the Savitzky-Golay length applied to the attitude-corrected
    altitude before differentiation.  Window 51 was measured to give the best
    physical-vz fusion on the training OOF.
    """
    altitude = _attitude_corrected_altitude(seq)
    if window > 1 and len(altitude) >= window and window % 2 == 1:
        from scipy.signal import savgol_filter
        altitude = savgol_filter(altitude, window, 2)
    return -np.gradient(altitude, seq.timestamps_sec).astype(np.float64)


def _phase_shift_velocity(
    seq: SequenceData,
    focal: float = 173.0,
    window_sec: float = 0.05,
    min_events: int = 500,
    min_response: float = 0.3,
) -> np.ndarray:
    """Horizontal velocity from de-rotated global event-frame phase shift.

    Phase correlation between consecutive event frames gives a global shift that
    is robust to event sparsity (Farneback fails on sparse event frames). The IMU
    angular velocity's mean rotational flow is subtracted analytically (focal
    length f from the competition paper), and the residual translational shift is
    scaled by the rangemeter depth to recover (vx, vy). Returns (n_timestamps, 2).
    """
    import cv2

    ts = seq.timestamps_sec
    n = len(ts)
    out = np.zeros((n, 2), dtype=np.float64)
    altitude = _attitude_corrected_altitude(seq)
    s2 = 100.0 ** 2 / 3.0  # mean squared centered pixel coordinate

    def _frame(lo: float, hi: float) -> np.ndarray:
        mask = (seq.events_t_sec >= lo) & (seq.events_t_sec < hi)
        x = seq.events_x[mask].astype(np.intp)
        y = seq.events_y[mask].astype(np.intp)
        fr = np.zeros((200, 200), dtype=np.float32)
        np.add.at(fr, (y, x), 1.0)
        return fr

    for i in range(1, n - 1):
        t = ts[i]
        f1 = _frame(t - window_sec, t)
        f2 = _frame(t, t + window_sec)
        if f1.sum() < min_events or f2.sum() < min_events:
            continue
        (dx, dy), resp = cv2.phaseCorrelate(f1, f2)
        if resp < min_response:
            continue
        p, q, r = seq.traj[i, 9], seq.traj[i, 10], seq.traj[i, 11]
        # mean rotational flow over the image (centered coords)
        urotx = -(focal + s2 / focal) * q
        uroty = (focal + s2 / focal) * p
        tx = dx - urotx * window_sec
        ty = dy - uroty * window_sec
        out[i, 0] = -tx * altitude[i] / (focal * window_sec)
        out[i, 1] = -ty * altitude[i] / (focal * window_sec)
    return out


def _timesurface_block(
    seq: SequenceData,
    t: float,
    window_sec: float,
    tau: float,
    vz_rm: float = 0.0,
) -> np.ndarray:
    """Time-surface optical-flow statistics at timestamp ``t``.

    Builds a decayed time surface over events in ``[t-window_sec, t)``, derives
    a flow field from its gradient (speed ~ 1/|grad|, direction = -grad), then
    returns divergence / mean-flow statistics. Physically, divergence ~ 2*vz/z
    and mean flow ~ -vx/z, -vy/z (up to camera scale), so multiplying by the
    rangemeter distance yields linear-velocity proxies.
    """
    et = seq.events_t_sec
    a0 = int(np.searchsorted(et, t - window_sec, side="left"))
    a1 = int(np.searchsorted(et, t, side="left"))
    n_ev = a1 - a0
    if n_ev < 8:
        return np.zeros(29, dtype=np.float64)

    x = seq.events_x[a0:a1].astype(np.intp)
    y = seq.events_y[a0:a1].astype(np.intp)
    tt = et[a0:a1]

    surface = np.zeros(_SENSOR_SIZE * _SENSOR_SIZE)
    # events are time-sorted, so later assignments overwrite earlier ones
    surface[y * _SENSOR_SIZE + x] = tt
    surface = surface.reshape(_SENSOR_SIZE, _SENSOR_SIZE)

    valid = surface > 0
    decayed = np.zeros_like(surface)
    decayed[valid] = np.exp(-(t - surface[valid]) / tau)

    gy, gx = np.gradient(decayed)
    gmag2 = gx * gx + gy * gy
    flow_pix = (gmag2 > 1e-8) & valid

    # Corrected time-surface flow: speed = T/(tau*|grad|), direction = -grad.
    # The T factor (decayed surface value) down-weights stale pixels, which is
    # essential for a usable flow field.
    fx = np.zeros_like(gx)
    fy = np.zeros_like(gy)
    fx[flow_pix] = -decayed[flow_pix] * gx[flow_pix] / (tau * gmag2[flow_pix])
    fy[flow_pix] = -decayed[flow_pix] * gy[flow_pix] / (tau * gmag2[flow_pix])
    speed = np.sqrt(fx * fx + fy * fy)
    if flow_pix.any():
        cap = float(np.percentile(speed[flow_pix], 98))
        if np.isfinite(cap) and cap > 0.0:
            fx = np.clip(fx, -cap, cap)
            fy = np.clip(fy, -cap, cap)

    div = np.gradient(fx, axis=1) + np.gradient(fy, axis=0)

    fx_v = fx[flow_pix]
    fy_v = fy[flow_pix]
    sp_v = speed[flow_pix]
    div_v = div[flow_pix]
    if fx_v.shape[0] == 0:
        return np.zeros(29, dtype=np.float64)

    fx_mean = float(fx_v.mean())
    fy_mean = float(fy_v.mean())
    div_mean = float(div_v.mean())
    sp_mean = float(sp_v.mean())
    sp_std = float(sp_v.std())
    div_std = float(div_v.std())

    # Direction-only flow (magnitude is miscalibrated by time-surface
    # saturation, but the direction carries strong low-altitude signal).
    gmag = np.sqrt(gx[flow_pix] ** 2 + gy[flow_pix] ** 2)
    dx_mean = float((-gx[flow_pix] / gmag).mean())
    dy_mean = float((-gy[flow_pix] / gmag).mean())

    rm_d, _ = _sample_range_meter(seq.range_meter, float(t))

    # Rotate the camera-frame flow direction into the global frame using the
    # IMU attitude so the feature is invariant to the lander's instantaneous
    # orientation (otherwise the flow->velocity mapping flips with attitude).
    pose = seq.traj[np.argmin(np.abs(seq.timestamps_sec - t)), 6:9]
    r_mat = _body_to_global_rotation(
        float(pose[0]), float(pose[1]), float(pose[2])
    )
    v_global = r_mat @ np.array([-fx_mean * rm_d, -fy_mean * rm_d, div_mean * rm_d / 2.0])
    dir_global = r_mat @ np.array([-dx_mean, -dy_mean, 0.0])

    # Attitude-derived velocity direction: the descent velocity is closely
    # aligned with the body z-axis (thrust alignment), so bz_x/bz_z ~ vx/vz
    # encodes the horizontal velocity direction the forest otherwise has to
    # re-derive from the raw pose angles.
    bz_dir = r_mat @ np.array([0.0, 0.0, 1.0])
    ratio_x = float(bz_dir[0] / bz_dir[2]) if abs(bz_dir[2]) > 1e-9 else 0.0
    ratio_y = float(bz_dir[1] / bz_dir[2]) if abs(bz_dir[2]) > 1e-9 else 0.0
    heading = float(np.arctan2(bz_dir[1], bz_dir[0]))

    # Attitude-scaled velocity proxies (v ~ vz_rm * bz_ratio).
    vx_att = float(vz_rm * ratio_x)
    vy_att = float(vz_rm * ratio_y)

    return np.array(
        [
            fx_mean,
            fy_mean,
            div_mean,
            sp_mean,
            sp_std,
            div_std,
            dx_mean,
            dy_mean,
            fx_mean * rm_d,
            fy_mean * rm_d,
            div_mean * rm_d,
            sp_mean * rm_d,
            v_global[0],
            v_global[1],
            v_global[2],
            dir_global[0],
            dir_global[1],
            dir_global[2],
            dx_mean * rm_d,
            dy_mean * rm_d,
            dir_global[0] * rm_d,
            dir_global[1] * rm_d,
            float(n_ev),
            ratio_x,
            ratio_y,
            heading,
            vx_att,
            vy_att,
            vz_rm,
        ],
        dtype=np.float64,
    )


def build_timesurface_features_for_sequence(
    seq: SequenceData,
    window_sec: float = 0.2,
    tau: float | list[float] = 0.05,
    grid_size: int = 0,
) -> np.ndarray:
    """Baseline features plus time-surface optical-flow statistics.

    ``tau`` may be a single value or a list of decay constants; with a list,
    the flow block is computed at each scale and concatenated (multi-scale
    direction captures fast low-altitude and slow high-altitude flow).
    ``grid_size`` is accepted for CLI compatibility with the enhanced
    extractor but does not add a grid.
    """
    del grid_size
    if not np.isfinite(window_sec) or window_sec <= 0.0:
        raise ValueError(f"window_sec must be finite and positive, got {window_sec}")
    taus = [tau] if isinstance(tau, (int, float, np.floating)) else list(tau)
    if not taus or any(not np.isfinite(t) or t <= 0.0 for t in taus):
        raise ValueError(f"tau must be finite and positive, got {taus}")

    baseline = build_features_for_sequence(seq, window_sec=window_sec)
    vz_rm = _smooth_altitude_vz(seq)
    flow_blocks = []
    for tau_i in taus:
        per_ts = []
        for k, t in enumerate(seq.timestamps_sec):
            per_ts.append(_timesurface_block(seq, t, window_sec, tau_i, vz_rm[k]))
        flow_blocks.append(np.vstack(per_ts))
    phase_vel = _phase_shift_velocity(seq)
    return np.hstack([baseline] + flow_blocks + [phase_vel])


def build_motion_timesurface_features_for_sequence(
    seq: SequenceData,
    window_sec: float = 0.2,
    tau: float | list[float] = 0.05,
    grid_size: int = 0,
    motion_cap: float = 200.0,
    motion_f: float = 241.4,
    motion_window: float = 0.2,
) -> np.ndarray:
    """Time-surface features plus a robust planar motion-field estimate.

    ``motion_f`` is the camera focal length in px used for the motion-field
    inversion.  The competition paper states the dataset was generated with
    focal length 1.207 (= 241.4 px at 200 px width, 45 deg FOV); using the
    correct value removes the systematic vx/vy scale bias.

    ``motion_window`` is the optical-flow frame half-window in seconds used for
    the motion-field feature (0.2s matches the fusion layer; the historical
    default of ``estimate_velocity_sequence`` was 0.1s).
    """
    if not np.isfinite(motion_cap) or motion_cap <= 0.0:
        raise ValueError(f"motion_cap must be finite and positive, got {motion_cap}")
    if not np.isfinite(motion_f) or motion_f <= 0.0:
        raise ValueError(f"motion_f must be finite and positive, got {motion_f}")
    if not np.isfinite(motion_window) or motion_window <= 0.0:
        raise ValueError(f"motion_window must be finite and positive, got {motion_window}")
    timesurface = build_timesurface_features_for_sequence(
        seq, window_sec=window_sec, tau=tau, grid_size=grid_size
    )
    motion = estimate_velocity_sequence(seq, f=motion_f, window_sec=motion_window)
    motion = np.clip(motion, -motion_cap, motion_cap)
    return np.hstack((timesurface, motion))


def build_adaptive_spectral_features_for_sequence(
    seq: SequenceData,
    window_sec: float = 0.2,
    tau: float | list[float] = 0.05,
    grid_size: int = 0,
    motion_cap: float = 200.0,
    cmax_min_half_window: float = 0.1,
    cmax_max_half_window: float = 0.5,
    cmax_min_events: int = 7000,
    cmax_max_events: int = 12000,
    cmax_cutoff_sigma: float = 30.0,
    cmax_step_xy: float = 20.0,
    cmax_step_z: float = 15.0,
    cmax_search_passes: int = 1,
) -> np.ndarray:
    """Motion/time-surface features plus adaptive spectral CMax diagnostics."""
    if not np.isfinite(motion_cap) or motion_cap <= 0.0:
        raise ValueError(f"motion_cap must be finite and positive, got {motion_cap}")
    timesurface = build_timesurface_features_for_sequence(
        seq, window_sec=window_sec, tau=tau, grid_size=grid_size
    )
    motion = np.clip(
        estimate_velocity_sequence(seq), -motion_cap, motion_cap
    )
    spectral = build_adaptive_spectral_cmax_features(
        seq,
        initial_velocity_world=motion,
        min_half_window_sec=cmax_min_half_window,
        max_half_window_sec=cmax_max_half_window,
        min_events=cmax_min_events,
        max_events=cmax_max_events,
        cutoff_sigma=cmax_cutoff_sigma,
        step_xy=cmax_step_xy,
        step_z=cmax_step_z,
        search_passes=cmax_search_passes,
    )
    spectral[:, :6] = np.clip(spectral[:, :6], -motion_cap, motion_cap)
    return np.hstack((timesurface, motion, spectral))


def build_cmax_confidence_features(
    adaptive_features: np.ndarray,
    step_xy: float = 20.0,
    step_z: float = 15.0,
) -> np.ndarray:
    """Select spectral-landscape features and add collapse-risk diagnostics."""
    features = np.asarray(adaptive_features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 92:
        raise ValueError(
            f"adaptive_features must have shape (n, 92), got {features.shape}"
        )
    if not np.all(np.isfinite(features)):
        raise ValueError("adaptive_features contains non-finite values")
    if not np.isfinite(step_xy) or step_xy <= 0.0:
        raise ValueError("step_xy must be finite and positive")
    if not np.isfinite(step_z) or step_z <= 0.0:
        raise ValueError("step_z must be finite and positive")

    rotations = np.stack(
        [
            _body_to_global(float(phi), float(theta), float(psi))
            for phi, theta, psi in features[:, 15:18]
        ]
    )
    correction_world = features[:, 74:77]
    correction_camera = np.einsum(
        "nij,nj->ni", np.swapaxes(rotations, 1, 2), correction_world
    )
    search_steps = np.array([step_xy, step_xy, step_z], dtype=np.float64)
    relative_axis_step = np.abs(correction_camera) / search_steps
    maximum_step = relative_axis_step.max(axis=1)
    step_norm = np.linalg.norm(relative_axis_step, axis=1)
    boundary_hit = (maximum_step >= 0.999).astype(np.float64)

    support_valid = features[:, 90] * features[:, 91]
    score_gain = features[:, 79]
    margin = np.clip(1.0 - maximum_step, 0.0, 1.0)
    gain_per_step = score_gain / (step_norm + 0.1)
    trusted_gain = score_gain * support_valid * margin
    collapse_risk = maximum_step * (
        2.0 - support_valid - features[:, 91]
    )
    scaled_gradient = features[:, 80:83] * search_steps
    scaled_curvature = features[:, 83:86] * (search_steps * search_steps)
    risk = np.column_stack(
        (
            relative_axis_step,
            maximum_step,
            step_norm,
            boundary_hit,
            support_valid,
            gain_per_step,
            trusted_gain,
            collapse_risk,
            scaled_gradient,
            scaled_curvature,
        )
    )

    gate = support_valid * margin
    gated_velocity = features[:, 68:71] + gate[:, None] * correction_world
    landscape = features[:, 77:86]
    return np.hstack(
        (features[:, :71], landscape, risk, gated_velocity, gate[:, None])
    )


def build_adaptive_spectral_confidence_features_for_sequence(
    seq: SequenceData,
    **kwargs,
) -> np.ndarray:
    """Build the 100-feature confidence-gated spectral CMax representation."""
    adaptive = build_adaptive_spectral_features_for_sequence(seq, **kwargs)
    return build_cmax_confidence_features(
        adaptive,
        step_xy=float(kwargs.get("cmax_step_xy", 20.0)),
        step_z=float(kwargs.get("cmax_step_z", 15.0)),
    )


def build_enhanced_features_for_sequence(
    seq: SequenceData,
    window_sec: float = 0.2,
    flow_lookback: float = 0.5,
    grid_size: int = 8,
) -> np.ndarray:
    """Extend the baseline features with directional optical-flow statistics.

    Adds, per timestamp:
      - event-rate asymmetry across the 4x4 grid (2 dims) -> flow direction
      - fine-grid histogram over ``grid_size`` bins (grid_size**2 dims;
        ``grid_size=0`` disables the fine grid to keep the vector compact)
      - centroid velocity (dx, dy) over ``flow_lookback`` (2 dims)
      - spread expansion / divergence proxy (3 dims: dstd_x, dstd_y, div)
      - range-scaled physical velocity proxies (3 dims)
      - IMU pose deltas over ``flow_lookback`` (3 dims: dphi,dtheta,dpsi)
      - multi-scale event counts (2 dims: 0.05s and 0.5s windows)
    The 37 baseline dims are unchanged, so the two extractors are composable
    and the baseline remains reproducible.
    """
    if not np.isfinite(window_sec) or window_sec <= 0.0:
        raise ValueError(f"window_sec must be finite and positive, got {window_sec}")
    if not np.isfinite(flow_lookback) or flow_lookback <= 0.0:
        raise ValueError(
            f"flow_lookback must be finite and positive, got {flow_lookback}"
        )
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 0:
        raise ValueError(f"grid_size must be a non-negative integer, got {grid_size}")
    grid_size = int(grid_size)

    ts = seq.timestamps_sec
    ex, ey, ep, et = seq.events_x, seq.events_y, seq.events_p, seq.events_t_sec
    rm = seq.range_meter
    rt, rd = rm[:, 0], rm[:, 1]
    out = []
    for i, t in enumerate(ts):
        # --- baseline 37-dim block (mirrors build_features_for_sequence) ---
        w_slice = _window_slice(et, t - window_sec, t)
        xw, yw, pw, tw = ex[w_slice], ey[w_slice], ep[w_slice], et[w_slice]
        n = float(xw.shape[0])
        n_pos = float(np.sum(pw > 0.5))
        n_neg = float(np.sum(pw <= 0.5))
        polarity_ratio = _safe_ratio(n_pos - n_neg, n)
        x_mean, y_mean, x_std, y_std = _centroid_std(xw, yw)
        if n > 0:
            t_rel = tw - tw.min()
            t_span = float(t_rel.max())
            t_q25, t_q50, t_q75 = np.quantile(t_rel, [0.25, 0.5, 0.75]).tolist()
        else:
            t_span = t_q25 = t_q50 = t_q75 = 0.0
        event_rate = _safe_ratio(n, window_sec)
        rm_d, rm_t = _sample_range_meter(rm, float(t))
        pose = seq.traj[np.argmin(np.abs(ts - t)), 6:12]
        grid4 = _grid_hist(xw, yw, grid_size=4) if n > 0 else np.zeros(16)
        baseline = np.concatenate(
            [
                np.array(
                    [n, n_pos, n_neg, polarity_ratio, x_mean, y_mean, x_std,
                     y_std, t_span, t_q25, t_q50, t_q75, event_rate, rm_d, rm_t]
                ),
                pose.astype(np.float64),
                grid4.astype(np.float64),
            ]
        )

        # --- long-window statistics for flow (ending at t and at t-LB) ---
        lb_slice = _window_slice(et, t - flow_lookback, t)
        lb_x, lb_y = ex[lb_slice], ey[lb_slice]
        lb_cx, lb_cy, lb_sx, lb_sy = _centroid_std(lb_x, lb_y)

        prev_hi = t - flow_lookback
        prev_slice = _window_slice(et, prev_hi - window_sec, prev_hi)
        pv_x, pv_y = ex[prev_slice], ey[prev_slice]
        pv_cx, pv_cy, pv_sx, pv_sy = _centroid_std(pv_x, pv_y)

        dcx = _safe_ratio(lb_cx - pv_cx, window_sec)
        dcy = _safe_ratio(lb_cy - pv_cy, window_sec)
        dsx = _safe_ratio(lb_sx - pv_sx, window_sec)
        dsy = _safe_ratio(lb_sy - pv_sy, window_sec)
        div = dsx + dsy

        # --- multi-scale event counts ---
        n_005 = float(_window_slice(et, t - 0.05, t).stop - _window_slice(et, t - 0.05, t).start)
        n_050 = float(lb_slice.stop - lb_slice.start)

        # --- IMU pose deltas over the lookback ---
        prev_idx = int(np.searchsorted(ts, prev_hi, side="left"))
        prev_idx = max(prev_idx, 0)
        pose_prev = seq.traj[prev_idx, 6:9]
        dphi, dtheta, dpsi = (pose[:3] - pose_prev).astype(np.float64)

        # --- directional asymmetry from the 4x4 grid (row/col sums) ---
        grid_matrix = grid4.reshape(4, 4)
        left = float(grid_matrix[:, :2].sum())
        right = float(grid_matrix[:, 2:].sum())
        bottom = float(grid_matrix[2:, :].sum())
        top = float(grid_matrix[:2, :].sum())
        asym_x = _safe_ratio(right - left, right + left)
        asym_y = _safe_ratio(bottom - top, bottom + top)

        # --- fine grid (optional; 0 disables to keep the vector compact) ---
        if grid_size > 0:
            grid8 = (
                _grid_hist(xw, yw, grid_size=grid_size)
                if n > 0
                else np.zeros(grid_size ** 2)
            )
            flow = np.concatenate(
                [
                    np.array(
                        [dcx, dcy, dsx, dsy, div,
                         dcx * rm_d, dcy * rm_d, div * rm_d,
                         dphi, dtheta, dpsi,
                         n_005, n_050,
                         asym_x, asym_y]
                    ),
                    grid8.astype(np.float64),
                ]
            )
        else:
            flow = np.array(
                [dcx, dcy, dsx, dsy, div,
                 dcx * rm_d, dcy * rm_d, div * rm_d,
                 dphi, dtheta, dpsi,
                 n_005, n_050,
                 asym_x, asym_y]
            )
        out.append(np.concatenate([baseline, flow]))
    return np.vstack(out)
