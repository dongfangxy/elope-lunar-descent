"""Low-dimensional dynamics trajectory fit (prototype).

Model
-----
The ELOPE trajectories come from a 12-DOF fuel-optimal OCP, so the velocity
satisfies a = g * z_hat + alpha(t) * b3(t) with b3 the body-z axis in the
world frame (verified on the 28 training sequences: orthogonal residual
~3e-4 m/s^2).  Integrating gives

    v(t) = v0 + g * t * z_hat + int_0^t alpha(tau) * b3(tau) dtau

and the altitude follows from integrating v_z.  Writing the thrust profile
as alpha(t) = a0 * 1[t >= tc] + a1 * (t - tc) * 1[t >= tc] (coast phase is
pure free fall, powered phase is constant thrust with mass depletion) makes
the whole problem linear in (v0, h0, a0, a1) for a fixed ignition time tc.

Observations
------------
* h_obs: altitude from slant range and attitude.  Physical, transfers ~100%.
* velocity observation wf * flow + (1 - wf) * chain: the Farneback motion
  field inversion and the existing production chain.

The motion field carries a per-sequence scale bias (0.59-1.20 on the training
set), so a scalar s is fitted jointly; the range altitude anchors the absolute
scale.  (tc, s) are marginalised over a grid with a Gaussian prior on s
instead of being selected by arg-min.

Modes
-----
--split train  validation on the 28 training sequences (no ground truth is
                used anywhere in the fit, so this is an honest estimate).
--split test   inference on the 65 test sequences, writes a submission JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import load_sequence
from src.features.window_features import (
    _attitude_corrected_altitude,
    _body_to_global_rotation,
)
from src.models.motion_field import estimate_velocity_sequence
from src.validation.submission import (
    VELOCITY_KEYS,
    expected_submission_lengths,
    load_submission,
    validate_submission,
)


G_MOON = 1.623
SPARSE_TRAIN = (4, 9, 18, 19, 22, 25)


def body_z(seq) -> np.ndarray:
    """Body-z axis in the world frame at every trajectory timestamp."""
    return np.array(
        [_body_to_global_rotation(*row) for row in seq.traj[:, 6:9]]
    ) @ np.array([0.0, 0.0, 1.0])


def cumtrapz(values: np.ndarray, t: np.ndarray) -> np.ndarray:
    dt = np.diff(t)
    mid = 0.5 * (values[1:] + values[:-1])
    if values.ndim == 1:
        return np.concatenate([[0.0], np.cumsum(mid * dt)])
    return np.concatenate(
        [np.zeros((1, values.shape[1])), np.cumsum(mid * dt[:, None], axis=0)]
    )


def event_quality(seq, window_sec: float, log_floor: float) -> np.ndarray:
    """Event density proxy in [0, 1] at every trajectory timestamp."""
    timestamps = seq.timestamps_sec
    left = np.searchsorted(seq.events_t_sec, timestamps - window_sec, side="left")
    right = np.searchsorted(seq.events_t_sec, timestamps, side="left")
    counts = (right - left).astype(np.float64)
    return np.minimum(1.0, np.log1p(counts) / np.log1p(log_floor))


def metric(v_est: np.ndarray, v_true: np.ndarray, altitude: np.ndarray) -> float:
    """Official per-sequence error: mean of |dv| / z."""
    return float(np.mean(np.linalg.norm(v_est - v_true, axis=1) / altitude))


def fit_sequence(
    t: np.ndarray,
    b3: np.ndarray,
    h_obs: np.ndarray,
    obs: np.ndarray,
    *,
    w_alt: float,
    temp: float,
    prior_s: float,
    ramp: bool,
    tc_grid: np.ndarray,
    s_grid: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Bayesian model average over (ignition time, flow scale)."""
    n = t.shape[0]
    w = h_obs ** -2.0
    weights = np.tile(w, 4)
    weights[3 * n :] *= w_alt

    cand_r: list[float] = []
    cand_v: list[np.ndarray] = []
    cand_tc: list[float] = []
    cand_s: list[float] = []

    for tc in tc_grid:
        on = (t >= tc).astype(float)
        columns = [cumtrapz(on[:, None] * b3, t)]
        if ramp:
            columns.append(cumtrapz((on * (t - tc))[:, None] * b3, t))
        n_col = len(columns)

        design = np.zeros((4 * n, 4 + n_col))
        for axis in range(3):
            block = slice(axis * n, (axis + 1) * n)
            design[block, axis] = 1.0
            for j, col in enumerate(columns):
                design[block, 4 + j] = col[:, axis]
        block = slice(3 * n, 4 * n)
        design[block, 2] = -t
        design[block, 3] = 1.0
        for j, col in enumerate(columns):
            design[block, 4 + j] = -cumtrapz(col[:, 2], t)

        weighted = design * weights[:, None]
        pinv = np.linalg.pinv(weighted)

        for s in s_grid:
            rhs = np.concatenate(
                [
                    obs[:, 0] / s,
                    obs[:, 1] / s,
                    obs[:, 2] / s - G_MOON * t,
                    h_obs + G_MOON * t**2 / 2.0,
                ]
            )
            solution = pinv @ (rhs * weights)

            v_model = np.zeros((n, 3))
            v_model[:, 2] = G_MOON * t
            for j, col in enumerate(columns):
                v_model = v_model + solution[4 + j] * col
            v_model = v_model + solution[:3]

            h_model = solution[3] - solution[2] * t - G_MOON * t**2 / 2.0
            for j, col in enumerate(columns):
                h_model = h_model - solution[4 + j] * cumtrapz(col[:, 2], t)

            residual = float(
                np.sum(w[:, None] * (obs - s * v_model) ** 2)
                + w_alt * np.sum(w * (h_obs - h_model) ** 2)
            )
            cand_r.append(residual)
            cand_v.append(v_model)
            cand_tc.append(float(tc))
            cand_s.append(float(s))

    residuals = np.asarray(cand_r)
    r_min = float(residuals.min())
    sigma2 = max(r_min / (4 * n) * temp, 1e-12)
    log_w = -(residuals - r_min) / (2.0 * sigma2)
    if prior_s > 0.0:
        log_w = log_w - (np.asarray(cand_s) - 1.0) ** 2 / (2.0 * prior_s**2)
    log_w = log_w - log_w.max()
    post = np.exp(log_w)
    post = post / post.sum()

    v_mean = np.tensordot(post, np.stack(cand_v), axes=([0], [0]))
    arg = int(np.argmax(post))
    tc_array = np.asarray(cand_tc)
    diagnostics = {
        "tc_zero_mass": float(post[tc_array <= tc_grid[0]].sum()),
        "tc_map": cand_tc[arg],
        "s_map": cand_s[arg],
        "tc_mean": float(np.sum(post * np.asarray(cand_tc))),
        "s_mean": float(np.sum(post * np.asarray(cand_s))),
        "s_argmin": cand_s[int(np.argmin(residuals))],
        "residual_min": r_min,
    }
    return v_mean, diagnostics




def _bilinear_iwe_fast(wx: np.ndarray, wy: np.ndarray, size: int = 200) -> tuple[np.ndarray, float]:
    valid = (
        np.isfinite(wx)
        & np.isfinite(wy)
        & (wx >= 0.0)
        & (wx <= size - 1)
        & (wy >= 0.0)
        & (wy <= size - 1)
    )
    if not np.any(valid):
        return np.zeros((size, size), dtype=np.float32), 0.0
    x = wx[valid]
    y = wy[valid]
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, size - 1)
    y1 = np.minimum(y0 + 1, size - 1)
    dx = (x - x0).astype(np.float32)
    dy = (y - y0).astype(np.float32)
    image = np.zeros((size, size), dtype=np.float32)
    np.add.at(image, (y0, x0), (1.0 - dx) * (1.0 - dy))
    np.add.at(image, (y0, x1), dx * (1.0 - dy))
    np.add.at(image, (y1, x0), (1.0 - dx) * dy)
    np.add.at(image, (y1, x1), dx * dy)
    return image, float(np.mean(valid))


def refine_velocity_cmax(
    seq,
    v_init: np.ndarray,
    *,
    focal: float = 241.4,
    half_win: float = 0.25,
    n_wins: int = 24,
    max_events: int = 6000,
    sigma: float = 0.7,
    coarse_bound: float = 6.0,
    coarse_step: float = 2.0,
    fine_radius: float = 1.6,
    fine_step: float = 0.4,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Refine trajectory by a global velocity shift maximizing event alignment."""
    import cv2

    size = 200
    center = (size - 1) / 2.0
    t = seq.timestamps_sec
    et = seq.events_t_sec
    h_obs = _attitude_corrected_altitude(seq)
    idxs = np.linspace(min(30, len(t) - 1), len(t) - 2, n_wins, dtype=int)
    wins = []
    for idx in idxs:
        tref = float(t[idx])
        lo = int(np.searchsorted(et, tref - half_win, side="left"))
        hi = int(np.searchsorted(et, tref + half_win, side="left"))
        if hi - lo < 100:
            continue
        if hi - lo > max_events:
            sel = lo + (np.arange(max_events, dtype=np.int64) * (hi - lo - 1) // (max_events - 1))
        else:
            sel = np.arange(lo, hi, dtype=np.int64)
        ex = seq.events_x[sel].astype(np.float64)
        ey = seq.events_y[sel].astype(np.float64)
        dt = et[sel].astype(np.float64) - tref
        xc = ex - center
        yc = ey - center
        rot = _body_to_global_rotation(*seq.traj[idx, 6:9])
        n_cam = rot.T @ np.array([0.0, 0.0, 1.0])
        rho = float(np.interp(tref, seq.range_meter[:, 0], seq.range_meter[:, 1]))
        denom = n_cam[0] * xc + n_cam[1] * yc + n_cam[2] * focal
        safe_denom = np.where(np.abs(denom) < 1e-6, np.where(denom < 0.0, -1e-6, 1e-6), denom)
        depth = np.clip(np.abs(rho * n_cam[2] * focal / safe_denom), 1.0, 20000.0)
        p, q, r = seq.traj[idx, 9:12]
        rot_u = xc * yc / focal * p - (focal + xc * xc / focal) * q + yc * r
        rot_v = (focal + yc * yc / focal) * p - xc * yc / focal * q - xc * r
        wins.append((int(idx), ex, ey, dt, xc, yc, depth, rot_u, rot_v, rot, float(h_obs[idx])))

    if not wins:
        return v_init.copy(), (0.0, 0.0, 0.0)

    def score(dvx: float, dvy: float, dvz: float) -> float:
        dv_w = np.array([dvx, dvy, dvz], dtype=np.float64)
        tot = 0.0
        wsum = 0.0
        for idx, ex, ey, dt, xc, yc, depth, rot_u, rot_v, rot, hi in wins:
            vc = rot.T @ (v_init[idx] + dv_w)
            tu = (-focal * vc[0] + xc * vc[2]) / depth
            tv = (-focal * vc[1] + yc * vc[2]) / depth
            wx = ex - (tu + rot_u) * dt
            wy = ey - (tv + rot_v) * dt
            iwe, vf = _bilinear_iwe_fast(wx, wy, size)
            if vf < 0.1:
                continue
            if sigma > 0.0:
                iwe = cv2.GaussianBlur(iwe, (0, 0), sigma)
            te = float(iwe.sum())
            if te <= 1e-6:
                continue
            iwe_n = iwe / te
            wt = 1.0 / (hi * hi)
            tot += wt * float(np.sum(iwe_n * iwe_n))
            wsum += wt
        return tot / max(wsum, 1e-12)

    best = (-1.0, 0.0, 0.0, 0.0)
    for dx in np.arange(-coarse_bound, coarse_bound + 1e-9, coarse_step):
        for dy in np.arange(-coarse_bound, coarse_bound + 1e-9, coarse_step):
            sc = score(float(dx), float(dy), 0.0)
            if sc > best[0]:
                best = (sc, float(dx), float(dy), 0.0)
    cx, cy = best[1], best[2]
    for dx in np.arange(cx - fine_radius, cx + fine_radius + 1e-9, fine_step):
        for dy in np.arange(cy - fine_radius, cy + fine_radius + 1e-9, fine_step):
            sc = score(float(dx), float(dy), 0.0)
            if sc > best[0]:
                best = (sc, float(dx), float(dy), 0.0)
    return v_init + np.array([best[1], best[2], best[3]]), (best[1], best[2], best[3])


def load_flow(
    seq_ids: list[str],
    sequences: dict[str, object],
    cache: Path | None,
    focal: float,
    window: float,
) -> dict[str, np.ndarray]:
    if cache is not None and cache.exists():
        data = np.load(cache)
        return {sid: np.asarray(data["s" + sid], dtype=np.float64) for sid in seq_ids}
    flow: dict[str, np.ndarray] = {}
    for sid in seq_ids:
        estimate = estimate_velocity_sequence(
            sequences[sid], window_sec=window, f=focal
        )
        flow[sid] = np.clip(np.asarray(estimate, dtype=np.float64), -200.0, 200.0)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{"s" + sid: flow[sid] for sid in seq_ids})
    return flow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--flow-cache", type=Path, default=None)
    parser.add_argument("--focal-length", type=float, default=241.4)
    parser.add_argument("--motion-window", type=float, default=0.2)
    parser.add_argument(
        "--chain-oof",
        type=Path,
        default=Path(
            "ELOPE_World_First_Final_20260814/open_source_release/artifacts/"
            "validation/knn_residual_transfer_validation_20260813.npz"
        ),
    )
    parser.add_argument(
        "--chain-json",
        type=Path,
        default=Path(
            "outputs/submission_lightgbm_win02_f241_confidence_knnres_"
            "sg61_k1_s075_d075w050_20260813.json"
        ),
    )
    parser.add_argument("--flow-weight", type=float, default=0.5)
    parser.add_argument("--altitude-weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=16.0)
    parser.add_argument("--prior-sigma", type=float, default=0.1)
    parser.add_argument("--no-ramp", action="store_true")
    # tc <= 0 is mathematically identical to tc = 0 (all timestamps satisfy t >= tc and
    # span{1, t - tc} = span{1, t}), so a negative grid would only inflate the prior
    # weight of the "thrust on from the start" hypothesis.
    parser.add_argument("--tc-min", type=float, default=0.0)
    parser.add_argument("--fusion-weight-lo", type=float, default=0.5)
    parser.add_argument("--fusion-gamma", type=float, default=8.0)
    parser.add_argument("--fusion-window", type=float, default=0.5)
    parser.add_argument("--fusion-log-floor", type=float, default=3000.0)
    parser.add_argument("--no-fusion", action="store_true")
    parser.add_argument("--cmax-refine", action="store_true")
    parser.add_argument("--tc-max", type=float, default=70.0)
    parser.add_argument("--tc-step", type=float, default=1.0)
    parser.add_argument("--s-min", type=float, default=0.55)
    parser.add_argument("--s-max", type=float, default=1.45)
    parser.add_argument("--s-step", type=float, default=0.05)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()

    split_dir = args.dataset_root / args.split
    lengths = expected_submission_lengths(split_dir)
    seq_ids = sorted(lengths, key=lambda value: (len(value), value))
    sequences = {
        sid: load_sequence(split_dir / ("%04d.npz" % int(sid))) for sid in seq_ids
    }

    flow = load_flow(
        seq_ids, sequences, args.flow_cache, args.focal_length, args.motion_window
    )

    if args.split == "train":
        oof = np.load(args.chain_oof)["fixed_prediction"]
        chain = {sid: oof[i * 120 : (i + 1) * 120] for i, sid in enumerate(seq_ids)}
    else:
        submission = load_submission(args.chain_json)
        chain = {
            sid: np.column_stack(
                [
                    np.asarray(submission[sid][axis], dtype=np.float64)
                    for axis in VELOCITY_KEYS
                ]
            )
            for sid in seq_ids
        }

    tc_grid = np.arange(args.tc_min, args.tc_max + 1e-9, args.tc_step)
    s_grid = np.arange(args.s_min, args.s_max + 1e-9, args.s_step)

    result: dict[str, dict[str, list[float]]] = {}
    rows: list[dict] = []
    for sid in seq_ids:
        seq = sequences[sid]
        t = seq.timestamps_sec
        h_obs = _attitude_corrected_altitude(seq)
        obs = args.flow_weight * flow[sid] + (1.0 - args.flow_weight) * chain[sid]
        v_mean, diag = fit_sequence(
            t,
            body_z(seq),
            h_obs,
            obs,
            w_alt=args.altitude_weight,
            temp=args.temperature,
            prior_s=args.prior_sigma,
            ramp=not args.no_ramp,
            tc_grid=tc_grid,
            s_grid=s_grid,
        )
        if args.cmax_refine:
            v_dyn_ref, dv_cmax = refine_velocity_cmax(seq, v_mean, focal=args.focal_length)
        else:
            v_dyn_ref, dv_cmax = v_mean, (0.0, 0.0, 0.0)
        if args.no_fusion:
            v_out = v_dyn_ref
            weight = np.ones(len(t))
        else:
            quality = event_quality(seq, args.fusion_window, args.fusion_log_floor)
            weight = 1.0 - args.fusion_weight_lo * quality**args.fusion_gamma
            v_out = chain[sid] + weight[:, None] * (v_dyn_ref - chain[sid])
        result[sid] = {
            axis: v_out[:, axis_index].astype(float).tolist()
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        }
        row = {"seq": sid, "fusion_weight_mean": float(np.mean(weight)), "cmax_dv": list(dv_cmax)}
        row.update(diag)
        if args.split == "train":
            v_true = seq.traj[:, 3:6]
            altitude = -seq.traj[:, 2]
            row["metric"] = metric(v_out, v_true, altitude)
            row["dyn_metric"] = metric(v_mean, v_true, altitude)
            row["chain_metric"] = metric(chain[sid], v_true, altitude)
        rows.append(row)

    if args.split == "train":
        dense = [r for r in rows if int(r["seq"]) not in SPARSE_TRAIN]
        sparse = [r for r in rows if int(r["seq"]) in SPARSE_TRAIN]
        for name, group in (("all", rows), ("dense", dense), ("sparse", sparse)):
            print(
                "%-6s n=%2d  fit=%.6f  chain=%.6f"
                % (
                    name,
                    len(group),
                    float(np.mean([r["metric"] for r in group])),
                    float(np.mean([r["chain_metric"] for r in group])),
                )
            )
        print()
        print("seq  fit       chain     tc_map  s_map  s_mean")
        for r in rows:
            print(
                "%-3s  %.6f  %.6f  %5.1f  %5.2f  %5.2f"
                % (
                    r["seq"],
                    r["metric"],
                    r["chain_metric"],
                    r["tc_map"],
                    r["s_map"],
                    r["s_mean"],
                )
            )
    else:
        validate_submission(result, lengths)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(result), encoding="utf-8")
            print("wrote %s" % args.output_json)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(
                {
                    "split": args.split,
                    "params": {
                        "flow_weight": args.flow_weight,
                        "altitude_weight": args.altitude_weight,
                        "temperature": args.temperature,
                        "prior_sigma": args.prior_sigma,
                        "ramp": not args.no_ramp,
                        "fusion": not args.no_fusion,
                        "fusion_weight_lo": args.fusion_weight_lo,
                        "fusion_gamma": args.fusion_gamma,
                        "focal_length": args.focal_length,
                        "motion_window": args.motion_window,
                    },
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
