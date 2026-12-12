"""Evaluate the SOMIS-LAB CMax solver reproduction on training sequences.

Runs the differentiable Adam CMax optimizer (see ``src/models/cmax_torch.py``)
over every timestamp of the selected training sequences and reports the
official-style normalized velocity error.  CMax is unsupervised: ground truth
is used only for evaluation, so no cross-validation split is required.

The solver is seeded per sequence from a configurable source (the production
LightGBM OOF prior, a Farneback motion-field estimate, or zero).  Output is
written as a provenance-complete JSON plus an NPZ with the raw/smoothed
predictions.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import list_npz_files, load_sequence
from src.models.cmax_torch import (
    solve_sequence_torch,
    window_to_torch,
)
from src.models.contrast_maximization import prepare_cmax_window
from src.models.motion_field import estimate_velocity_sequence
from src.validation.metrics import (
    normalized_velocity_score,
    sequence_normalized_velocity_error,
)

SOURCE_FILES = (
    "scripts/evaluate_cmax_champion.py",
    "src/models/cmax_torch.py",
    "src/models/contrast_maximization.py",
    "src/models/motion_field.py",
    "src/data/io.py",
    "src/validation/metrics.py",
)

DEFAULT_PRIOR_NPZ = (
    "outputs/runs/lightgbm_motion_w2_leaf31_full_cv_20260810/cv_oof.npz"
)
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def _load_prior(prior_npz: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Map prior predictions by sequence id from the OOF NPZ.

    Returns ``(prior_by_sequence, groups)`` where ``prior_by_sequence[seq_id]``
    is the (T, 3) predicted velocity and ``groups`` is the raw group array used
    to derive the ids.
    """
    if not prior_npz.exists():
        raise FileNotFoundError(f"prior NPZ not found: {prior_npz}")
    with np.load(prior_npz, allow_pickle=False) as data:
        y_pred = np.asarray(data["y_pred"], dtype=np.float64)
        groups = np.asarray(data["groups"])
    if y_pred.ndim != 2 or y_pred.shape[1] != 3:
        raise ValueError(f"prior y_pred must have shape (n, 3), got {y_pred.shape}")
    prior_by_sequence: dict[str, np.ndarray] = {}
    for group in np.unique(groups):
        mask = groups == group
        sequence_id = str(int(group)) if np.issubdtype(groups.dtype, np.number) else str(group)
        prior_by_sequence[sequence_id] = y_pred[mask]
    return prior_by_sequence, groups


def _build_seed(
    seq,
    mode: str,
    prior_by_sequence: dict[str, np.ndarray],
    motion_cap: float,
    n_timestamps: int,
) -> np.ndarray:
    """Return the (T, 3) world-frame seed velocity for one sequence."""
    if mode == "zero":
        return np.zeros((n_timestamps, 3), dtype=np.float64)
    if mode == "prior":
        sequence_id = str(int(seq.sequence_id))
        if sequence_id not in prior_by_sequence:
            raise ValueError(
                f"prior missing predictions for training sequence {sequence_id}"
            )
        prior = np.asarray(prior_by_sequence[sequence_id], dtype=np.float64)
        if prior.shape[0] != n_timestamps:
            raise ValueError(
                f"prior length {prior.shape[0]} != timestamps {n_timestamps} "
                f"for sequence {sequence_id}"
            )
        return prior[:n_timestamps].copy()
    if mode == "motion":
        motion = estimate_velocity_sequence(seq)
        motion = np.clip(motion, -motion_cap, motion_cap)
        return motion[:n_timestamps].copy()
    raise ValueError(f"unknown init mode {mode!r}")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument(
        "--sequence-ids",
        type=str,
        default="",
        help="comma-separated training sequence ids (default: all train files)",
    )
    parser.add_argument("--max-sequences", type=int, default=0,
                        help="limit to the first N sorted train files (0=all)")
    parser.add_argument("--max-timestamps", type=int, default=0,
                        help="limit per-sequence timestamps (0=all 120)")
    parser.add_argument("--device", type=str, default="auto",
                        choices=("auto", "cpu"),
                        help="auto picks cuda when available")
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=("float32", "float64"))
    parser.add_argument("--init", type=str, default="prior",
                        choices=("prior", "zero", "motion"))
    parser.add_argument("--prior-npz", type=Path, default=Path(DEFAULT_PRIOR_NPZ))
    parser.add_argument("--motion-cap", type=float, default=200.0)
    parser.add_argument("--cmax-min-half-window", type=float, default=0.1)
    parser.add_argument("--cmax-max-half-window", type=float, default=0.5)
    parser.add_argument("--cmax-min-events", type=int, default=7000)
    parser.add_argument("--cmax-max-events", type=int, default=12000)
    parser.add_argument("--cutoff-sigma", type=float, default=30.0)
    parser.add_argument("--iwe-size", type=int, default=200)
    parser.add_argument("--lr", type=float, default=10.0)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--conv-tol", type=float, default=1e-8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lam", type=float, default=0.125)
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--reg-norm", type=str, default="l2", choices=("l1", "l2"))
    parser.add_argument("--velocity-clip", type=float, default=0.0)
    parser.add_argument("--min-valid-fraction", type=float, default=0.0)
    parser.add_argument("--smooth-threshold", type=float, default=20.0)
    parser.add_argument("--smooth-alpha-lo", type=float, default=0.0)
    parser.add_argument("--smooth-alpha-max", type=float, default=0.8)
    parser.add_argument("--anchor-mode", type=str, default="prev_raw",
                        choices=("prev_raw", "prev_smooth", "prior"))
    parser.add_argument("--warm-start-mode", type=str, default="prev_raw",
                        choices=("prev_raw", "prev_smooth", "prior"))
    parser.add_argument("--records", type=str, default="summary",
                        choices=("summary", "full"))
    parser.add_argument("--debug-numpy-alignment", action="store_true",
                        help="print torch vs numpy spectral score on the first timestamp")
    parser.add_argument("--output-json", type=Path,
                        default=Path(f"outputs/analysis/cmax_champion_{datetime.now().strftime('%Y%m%d')}.json"))
    parser.add_argument("--output-npz", type=Path)
    args = parser.parse_args()

    import torch

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device("cpu")
    )
    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    train_dir = args.dataset_root / "train"
    train_files = list_npz_files(train_dir)
    if not train_files:
        raise FileNotFoundError(f"No training NPZ files found in {train_dir}")
    if args.sequence_ids:
        selected = [item.strip() for item in args.sequence_ids.split(",") if item.strip()]
        train_files = [
            path for path in train_files
            if str(int(path.stem)) in selected or path.stem in selected
        ]
        if not train_files:
            raise ValueError(f"no train files matched sequence ids {selected}")
    if args.max_sequences:
        train_files = train_files[: args.max_sequences]

    prior_by_sequence: dict[str, np.ndarray] = {}
    if args.init == "prior":
        prior_by_sequence, _ = _load_prior(args.prior_npz)

    all_y_true: list[np.ndarray] = []
    all_raw: list[np.ndarray] = []
    all_smooth: list[np.ndarray] = []
    all_prior: list[np.ndarray] = []
    all_altitude: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    sequence_details: list[dict] = []
    records: list[dict] = []
    total_start = perf_counter()

    for file_index, file_path in enumerate(train_files):
        sequence_start = perf_counter()
        seq = load_sequence(file_path)
        n_timestamps = (
            len(seq.timestamps_sec)
            if args.max_timestamps <= 0
            else min(len(seq.timestamps_sec), args.max_timestamps)
        )
        sequence_id = str(int(seq.sequence_id))

        masked = replace(seq, traj=np.asarray(seq.traj, dtype=np.float64).copy())
        masked.traj[:, :6] = np.nan
        windows = []
        for index in range(n_timestamps):
            prepared = prepare_cmax_window(
                masked,
                index,
                min_half_window_sec=args.cmax_min_half_window,
                max_half_window_sec=args.cmax_max_half_window,
                min_events=args.cmax_min_events,
                max_events=args.cmax_max_events,
            )
            windows.append(window_to_torch(prepared, device=device, dtype=dtype))

        seed = _build_seed(
            seq, args.init, prior_by_sequence, args.motion_cap, n_timestamps
        )
        solver_kwargs = {
            "lr": args.lr,
            "max_iter": args.max_iter,
            "conv_tol": args.conv_tol,
            "patience": args.patience,
            "lam": args.lam,
            "eps": args.eps,
            "reg_norm": args.reg_norm,
            "cutoff_sigma": args.cutoff_sigma,
            "size": args.iwe_size,
            "velocity_clip": args.velocity_clip,
            "min_valid_fraction": args.min_valid_fraction,
            "smooth_threshold": args.smooth_threshold,
            "smooth_alpha_lo": args.smooth_alpha_lo,
            "smooth_alpha_max": args.smooth_alpha_max,
            "anchor_mode": args.anchor_mode,
            "warm_start_mode": args.warm_start_mode,
            "dtype": dtype,
            "device": device,
        }
        result = solve_sequence_torch(windows, seed, **solver_kwargs)

        if args.debug_numpy_alignment and file_index == 0 and windows:
            from src.models.cmax_torch import gaussian_high_pass_torch
            from src.models.contrast_maximization import spectral_score

            debug_win = windows[0]
            debug_prepared = prepare_cmax_window(
                masked, 0,
                min_half_window_sec=args.cmax_min_half_window,
                max_half_window_sec=args.cmax_max_half_window,
                min_events=args.cmax_min_events,
                max_events=args.cmax_max_events,
            )
            high_pass = gaussian_high_pass_torch(
                args.iwe_size, args.cutoff_sigma, device=device, dtype=dtype
            )
            torch_score = float(
                spectral_score_torch_at(debug_win, result["per_point"][0]["velocity_camera"], high_pass)
            )
            numpy_score = float(
                spectral_score(debug_prepared, np.asarray(result["per_point"][0]["velocity_camera"], dtype=np.float64))[0]
            )
            print(
                f"[debug-numpy-alignment] torch J={torch_score:.8f} numpy J={numpy_score:.8f} "
                f"diff={abs(torch_score - numpy_score):.2e}",
                file=sys.stderr,
            )

        y_true = np.asarray(seq.traj[:n_timestamps, 3:6], dtype=np.float64)
        altitude = np.asarray(seq.traj[:n_timestamps, 2], dtype=np.float64)
        raw_pred = np.asarray(result["raw_world"], dtype=np.float64)
        smooth_pred = np.asarray(result["smoothed_world"], dtype=np.float64)
        prior_pred = (
            np.asarray(prior_by_sequence[sequence_id][:n_timestamps], dtype=np.float64)
            if args.init == "prior"
            else np.full_like(raw_pred, np.nan)
        )

        raw_score = sequence_normalized_velocity_error(y_true, raw_pred, altitude)
        smooth_score = sequence_normalized_velocity_error(y_true, smooth_pred, altitude)
        prior_score = (
            sequence_normalized_velocity_error(y_true, prior_pred, altitude)
            if args.init == "prior"
            else None
        )
        mean_iterations = float(np.mean([p["iterations_used"] for p in result["per_point"]]))
        mean_valid = float(np.mean([p["valid_fraction"] for p in result["per_point"]]))
        sequence_details.append(
            {
                "sequence_id": sequence_id,
                "n_timestamps": int(n_timestamps),
                "events_total": int(seq.events_t_sec.shape[0]),
                "raw_score": raw_score,
                "smoothed_score": smooth_score,
                "prior_score": prior_score,
                "cmax_smoothed_vs_prior": (
                    None
                    if prior_score is None
                    else (smooth_score / prior_score - 1.0)
                ),
                "mean_iterations": mean_iterations,
                "mean_valid_fraction": mean_valid,
                "seconds": perf_counter() - sequence_start,
            }
        )
        all_y_true.append(y_true)
        all_raw.append(raw_pred)
        all_smooth.append(smooth_pred)
        if args.init == "prior":
            all_prior.append(prior_pred)
        all_altitude.append(altitude)
        all_groups.append(np.full(n_timestamps, int(seq.sequence_id), dtype=np.int64))
        if args.records == "full":
            for point in result["per_point"]:
                record = {"sequence_id": sequence_id}
                record.update(point)
                record["evaluation_only_normalised_error"] = float(
                    np.linalg.norm(
                        np.asarray(point["velocity_world"], dtype=np.float64)
                        - y_true[point["trajectory_index"]]
                    )
                    / abs(altitude[point["trajectory_index"]])
                )
                records.append(record)
        prior_score_text = (
            f"{prior_score:.6f}" if prior_score is not None else "n/a"
        )
        print(
            f"sequence={sequence_id} raw={raw_score:.6f} smooth={smooth_score:.6f} "
            f"prior={prior_score_text} seconds={perf_counter() - sequence_start:.2f}",
            file=sys.stderr,
        )

    y_all = np.vstack(all_y_true)
    raw_all = np.vstack(all_raw)
    smooth_all = np.vstack(all_smooth)
    altitude_all = np.concatenate(all_altitude)
    groups_all = np.concatenate(all_groups)
    cmax_raw_score = normalized_velocity_score(y_all, raw_all, altitude_all, groups_all)
    cmax_smoothed_score = normalized_velocity_score(
        y_all, smooth_all, altitude_all, groups_all
    )
    prior_score = None
    blend_sweep = None
    if args.init == "prior":
        prior_all = np.vstack(all_prior)
        prior_score = normalized_velocity_score(
            y_all, prior_all, altitude_all, groups_all
        )
        blend_sweep = {}
        for weight in BLEND_WEIGHTS:
            blended = weight * smooth_all + (1.0 - weight) * prior_all
            blend_sweep[str(weight)] = normalized_velocity_score(
                y_all, blended, altitude_all, groups_all
            )

    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "somis_lab_cmax_solver_reproduction",
        "status": "evaluation_on_train_sequences_gt_eval_only",
        "ground_truth_usage": "evaluation_only",
        "config": {
            "dataset_root": str(args.dataset_root.resolve()),
            "sequence_ids": [str(int(p.stem)) for p in train_files],
            "max_sequences": args.max_sequences,
            "max_timestamps": args.max_timestamps,
            "device": str(device),
            "dtype": args.dtype,
            "init": args.init,
            "prior_npz": str(args.prior_npz),
            "motion_cap": args.motion_cap,
            "cmax": {
                "min_half_window_sec": args.cmax_min_half_window,
                "max_half_window_sec": args.cmax_max_half_window,
                "min_events": args.cmax_min_events,
                "max_events": args.cmax_max_events,
                "cutoff_sigma": args.cutoff_sigma,
                "iwe_size": args.iwe_size,
            },
            "optimizer": {
                "lr": args.lr,
                "max_iter": args.max_iter,
                "conv_tol": args.conv_tol,
                "patience": args.patience,
                "lam": args.lam,
                "eps": args.eps,
                "reg_norm": args.reg_norm,
                "velocity_clip": args.velocity_clip,
                "min_valid_fraction": args.min_valid_fraction,
            },
            "smoothing": {
                "threshold": args.smooth_threshold,
                "alpha_lo": args.smooth_alpha_lo,
                "alpha_max": args.smooth_alpha_max,
                "anchor_mode": args.anchor_mode,
                "warm_start_mode": args.warm_start_mode,
            },
            "records": args.records,
        },
        "runtime": {
            "seconds_total": perf_counter() - total_start,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "source_sha256": _source_sha256(),
        "sequence_count": int(len(train_files)),
        "record_count": int(y_all.shape[0]),
        "prior_score": prior_score,
        "cmax_raw_score": cmax_raw_score,
        "cmax_smoothed_score": cmax_smoothed_score,
        "cmax_smoothed_vs_prior": (
            None if prior_score is None else (cmax_smoothed_score / prior_score - 1.0)
        ),
        "blend_sweep": blend_sweep,
        "sequence_details": sequence_details,
    }
    if args.records == "full":
        payload["records"] = records

    _atomic_write_json(args.output_json, payload)
    if args.output_npz is not None:
        args.output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output_npz,
            y_true=y_all,
            y_pred_raw=raw_all,
            y_pred_smooth=smooth_all,
            prior=prior_all if args.init == "prior" else raw_all,
            altitude=altitude_all,
            groups=groups_all,
        )
    summary = {
        "prior_score": prior_score,
        "cmax_raw_score": cmax_raw_score,
        "cmax_smoothed_score": cmax_smoothed_score,
        "cmax_smoothed_vs_prior": payload["cmax_smoothed_vs_prior"],
        "blend_sweep": blend_sweep,
    }
    print(json.dumps(summary, indent=2))
    print(f"saved={args.output_json}")


def spectral_score_torch_at(win, velocity_camera: list, high_pass) -> float:
    """Small helper to evaluate the torch spectral score at a camera velocity."""
    import torch

    velocity = torch.as_tensor(
        np.asarray(velocity_camera, dtype=np.float64),
        dtype=high_pass.dtype,
        device=high_pass.device,
    )
    from src.models.cmax_torch import spectral_energy_torch

    return float(spectral_energy_torch(win, velocity, high_pass=high_pass)[0])


if __name__ == "__main__":
    main()
