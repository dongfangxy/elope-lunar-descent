"""Robust motion-only physics blend followed by sequence SG smoothing.

This script is an additive alternative to ``blend_motion_physics.py``. It
keeps the model submission unchanged, median-filters only the optical-flow
motion estimate, performs the established adaptive physics blend, and then
applies Savitzky-Golay smoothing to the complete fused trajectory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import median_filter


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import load_sequence
from src.features.window_features import _smooth_altitude_vz
from src.models.motion_field import estimate_velocity_sequence
from src.models.smoothing import smooth_velocity_sequences
from src.validation.submission import (
    VELOCITY_KEYS,
    expected_submission_lengths,
    load_submission,
    validate_submission,
)


SOURCE_FILES = (
    "scripts/blend_motion_physics_robust.py",
    "src/data/io.py",
    "src/features/window_features.py",
    "src/models/motion_field.py",
    "src/models/smoothing.py",
    "src/validation/submission.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: _sha256(ROOT / relative_path)
        for relative_path in SOURCE_FILES
    }


def _validated_odd_window(window: int, name: str, minimum: int) -> int:
    if not isinstance(window, Integral) or isinstance(window, bool):
        raise ValueError(f"{name} must be an odd integer >= {minimum}")
    value = int(window)
    if value < minimum or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer >= {minimum}")
    return value


def _validated_weight(weight: float, name: str) -> float:
    value = float(weight)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return value


def _event_quality(seq, count: int, window_sec: float, log_floor: float) -> np.ndarray:
    timestamps = np.asarray(seq.timestamps_sec[:count], dtype=np.float64)
    left = np.searchsorted(seq.events_t_sec, timestamps - window_sec, side="left")
    right = np.searchsorted(seq.events_t_sec, timestamps, side="left")
    counts = (right - left).astype(np.float64)
    return np.minimum(1.0, np.log1p(counts) / np.log1p(log_floor))


def robustify_motion(motion: np.ndarray, median_window: int) -> np.ndarray:
    """Median-filter a single sequence along time without mixing axes."""
    median_window = _validated_odd_window(
        median_window, "motion_median_window", minimum=1
    )
    values = np.asarray(motion, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"motion must have shape (n, 3), got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("motion contains non-finite values")
    if median_window == 1:
        return values.copy()
    return median_filter(values, size=(median_window, 1), mode="nearest")


def fuse_sequence_arrays(
    model: np.ndarray,
    motion: np.ndarray,
    physical_vz: np.ndarray,
    horizontal_weight: np.ndarray,
    weight_vz: float,
) -> np.ndarray:
    """Fuse validated model and physics arrays for one sequence."""
    model_values = np.asarray(model, dtype=np.float64)
    motion_values = np.asarray(motion, dtype=np.float64)
    vz_values = np.asarray(physical_vz, dtype=np.float64)
    weights = np.asarray(horizontal_weight, dtype=np.float64)
    if model_values.ndim != 2 or model_values.shape[1] != 3:
        raise ValueError(f"model must have shape (n, 3), got {model_values.shape}")
    if motion_values.shape != model_values.shape:
        raise ValueError("motion shape must equal model shape")
    if vz_values.shape != (model_values.shape[0],):
        raise ValueError("physical_vz length must equal model length")
    if weights.shape != (model_values.shape[0],):
        raise ValueError("horizontal_weight length must equal model length")
    if not all(
        np.all(np.isfinite(values))
        for values in (model_values, motion_values, vz_values, weights)
    ):
        raise ValueError("blend inputs contain non-finite values")
    if np.any((weights < 0.0) | (weights > 1.0)):
        raise ValueError("horizontal_weight values must be within [0, 1]")
    weight_vz = _validated_weight(weight_vz, "weight_vz")

    fused = model_values.copy()
    fused[:, :2] = (
        weights[:, None] * motion_values[:, :2]
        + (1.0 - weights[:, None]) * model_values[:, :2]
    )
    fused[:, 2] = weight_vz * vz_values + (1.0 - weight_vz) * model_values[:, 2]
    return fused


def _jump_diagnostics(values: np.ndarray) -> dict[str, float]:
    jumps = np.linalg.norm(np.diff(values, axis=0), axis=1)
    if jumps.size == 0:
        return {"jump_p99": 0.0, "jump_max": 0.0}
    return {
        "jump_p99": float(np.quantile(jumps, 0.99)),
        "jump_max": float(jumps.max()),
    }


def robust_blend_submission(
    submission: dict,
    split_dir: Path,
    motion_median_window: int = 17,
    post_smooth_window: int = 31,
    motion_window: float = 0.2,
    focal_length: float = 241.4,
    motion_cap: float = 200.0,
    weight_h_lo: float = 0.0,
    weight_h_hi: float = 0.85,
    quality_window_sec: float = 0.5,
    quality_log_floor: float = 3000.0,
    weight_vz: float = 0.5,
    physical_vz_smooth_window: int = 51,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict]]:
    """Return a robust fused submission and per-sequence diagnostics."""
    motion_median_window = _validated_odd_window(
        motion_median_window, "motion_median_window", minimum=1
    )
    post_smooth_window = _validated_odd_window(
        post_smooth_window, "post_smooth_window", minimum=3
    )
    physical_vz_smooth_window = _validated_odd_window(
        physical_vz_smooth_window, "physical_vz_smooth_window", minimum=3
    )
    weight_h_lo = _validated_weight(weight_h_lo, "weight_h_lo")
    weight_h_hi = _validated_weight(weight_h_hi, "weight_h_hi")
    weight_vz = _validated_weight(weight_vz, "weight_vz")
    if weight_h_lo > weight_h_hi:
        raise ValueError("weight_h_lo must not exceed weight_h_hi")
    for value, name in (
        (motion_window, "motion_window"),
        (focal_length, "focal_length"),
        (motion_cap, "motion_cap"),
        (quality_window_sec, "quality_window_sec"),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(quality_log_floor) or quality_log_floor <= 1.0:
        raise ValueError("quality_log_floor must be finite and > 1")

    expected_lengths = expected_submission_lengths(split_dir)
    lengths = validate_submission(submission, expected_lengths)
    result: dict[str, dict[str, list[float]]] = {}
    diagnostics: dict[str, dict] = {}

    for sequence_id in sorted(lengths, key=lambda value: (len(value), value)):
        count = int(lengths[sequence_id])
        seq = load_sequence(split_dir / f"{int(sequence_id):04d}.npz")
        model = np.column_stack(
            [
                np.asarray(submission[sequence_id][axis], dtype=np.float64)
                for axis in VELOCITY_KEYS
            ]
        )
        motion_raw = np.clip(
            estimate_velocity_sequence(
                seq, window_sec=motion_window, f=focal_length
            ),
            -motion_cap,
            motion_cap,
        )
        if motion_raw.shape != (count, 3):
            raise ValueError(
                f"motion shape {motion_raw.shape} != ({count}, 3) for {sequence_id}"
            )
        motion_robust = robustify_motion(motion_raw, motion_median_window)
        physical_vz = _smooth_altitude_vz(
            seq, window=physical_vz_smooth_window
        )
        if physical_vz.shape != (count,):
            raise ValueError(
                f"physical vz shape {physical_vz.shape} != ({count},) for {sequence_id}"
            )
        quality = _event_quality(
            seq, count, quality_window_sec, quality_log_floor
        )
        horizontal_weight = weight_h_lo + (weight_h_hi - weight_h_lo) * quality
        fused = fuse_sequence_arrays(
            model, motion_robust, physical_vz, horizontal_weight, weight_vz
        )
        smoothed = smooth_velocity_sequences(
            fused, np.zeros(count, dtype=np.int64), post_smooth_window
        )
        result[sequence_id] = {
            axis: smoothed[:, axis_index].astype(float).tolist()
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        }
        diagnostics[sequence_id] = {
            "n_timestamps": count,
            "quality_mean": float(quality.mean()),
            "horizontal_weight_mean": float(horizontal_weight.mean()),
            "motion_raw": _jump_diagnostics(motion_raw),
            "motion_robust": _jump_diagnostics(motion_robust),
            "fused": _jump_diagnostics(fused),
            "output": _jump_diagnostics(smoothed),
            "motion_median_max_absolute_shift": float(
                np.max(np.abs(motion_robust - motion_raw))
            ),
            "output_max_absolute_shift_vs_model": {
                axis: float(np.max(np.abs(smoothed[:, axis_index] - model[:, axis_index])))
                for axis_index, axis in enumerate(VELOCITY_KEYS)
            },
        }

    validate_submission(result, expected_lengths)
    return result, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub-json", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--motion-median-window", type=int, default=17)
    parser.add_argument("--post-smooth-window", type=int, default=31)
    parser.add_argument("--motion-window", type=float, default=0.2)
    parser.add_argument("--focal-length", type=float, default=241.4)
    parser.add_argument("--motion-cap", type=float, default=200.0)
    parser.add_argument("--weight-h-lo", type=float, default=0.0)
    parser.add_argument("--weight-h-hi", type=float, default=0.85)
    parser.add_argument("--quality-window-sec", type=float, default=0.5)
    parser.add_argument("--quality-log-floor", type=float, default=3000.0)
    parser.add_argument("--weight-vz", type=float, default=0.5)
    parser.add_argument("--physical-vz-smooth-window", type=int, default=51)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()

    split_dir = args.dataset_root / args.split
    submission = load_submission(args.sub_json)
    start = perf_counter()
    output, per_sequence = robust_blend_submission(
        submission,
        split_dir,
        motion_median_window=args.motion_median_window,
        post_smooth_window=args.post_smooth_window,
        motion_window=args.motion_window,
        focal_length=args.focal_length,
        motion_cap=args.motion_cap,
        weight_h_lo=args.weight_h_lo,
        weight_h_hi=args.weight_h_hi,
        quality_window_sec=args.quality_window_sec,
        quality_log_floor=args.quality_log_floor,
        weight_vz=args.weight_vz,
        physical_vz_smooth_window=args.physical_vz_smooth_window,
    )
    seconds = perf_counter() - start

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, ensure_ascii=False), encoding="utf-8"
    )
    output_sha256 = _sha256(args.output_json)
    metadata_path = args.metadata_json or args.output_json.with_suffix(".meta.json")
    metadata = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "model_sg43_motion_median_adaptive_physics_blend_post_sg",
        "evidence_boundary": (
            "This file is a deterministic candidate, not a platform score."
        ),
        "input_submission": str(args.sub_json),
        "input_sha256": _sha256(args.sub_json),
        "output_submission": str(args.output_json),
        "output_sha256": output_sha256,
        "dataset_root": str(args.dataset_root.resolve()),
        "split": args.split,
        "configuration": {
            "input_model_pre_smooth_window": 43,
            "motion_median_window": args.motion_median_window,
            "post_smooth_window": args.post_smooth_window,
            "motion_window_sec": args.motion_window,
            "focal_length_px": args.focal_length,
            "motion_cap": args.motion_cap,
            "horizontal_weight_low": args.weight_h_lo,
            "horizontal_weight_high": args.weight_h_hi,
            "quality_window_sec": args.quality_window_sec,
            "quality_log_floor": args.quality_log_floor,
            "physical_vz_weight": args.weight_vz,
            "physical_vz_smooth_window": args.physical_vz_smooth_window,
            "random_state": args.random_state,
        },
        "operation_order": (
            "model SG43 -> motion estimate -> motion-only median -> adaptive "
            "physics blend -> all-axis SG"
        ),
        "sequence_count": len(output),
        "timestamp_count": sum(len(row["vz"]) for row in output.values()),
        "per_sequence": per_sequence,
        "runtime": {
            "seconds": seconds,
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "numpy": np.__version__,
        },
        "source_sha256": _source_sha256(),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"saved={args.output_json}")
    print(f"sha256={output_sha256}")
    print(f"metadata={metadata_path}")
    print(f"runtime_seconds={seconds:.3f}")


if __name__ == "__main__":
    main()
