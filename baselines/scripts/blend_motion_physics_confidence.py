"""Confidence-gated motion/physics blend for the final ELOPE candidate.

The script is an additive alternative to ``blend_motion_physics_robust.py``.
It keeps all existing submissions unchanged and reduces the horizontal
motion weight only where the raw optical-flow estimate is locally unstable.
All inputs used by the gate are visible on the test split.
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
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.blend_motion_physics_robust import (
    _event_quality,
    _jump_diagnostics,
    _validated_odd_window,
    _validated_weight,
    fuse_sequence_arrays,
    robustify_motion,
)
from src.data.io import load_sequence
from src.features.window_features import _smooth_altitude_vz
from src.models.motion_field import estimate_velocity_sequence
from src.validation.submission import (
    VELOCITY_KEYS,
    expected_submission_lengths,
    load_submission,
    validate_submission,
)


SOURCE_FILES = (
    "scripts/blend_motion_physics_confidence.py",
    "scripts/blend_motion_physics_robust.py",
    "src/data/io.py",
    "src/features/window_features.py",
    "src/models/motion_field.py",
    "src/validation/submission.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: _sha256(ROOT / relative_path)
        for relative_path in SOURCE_FILES
    }


def motion_confidence_gate(
    motion_raw: np.ndarray,
    median_window: int = 17,
    tau: float = 20.0,
    minimum: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(median_motion, horizontal_dispersion, confidence_gate)``.

    The dispersion is the Euclidean norm of the rolling, Gaussian-consistent
    MAD of raw ``vx`` and ``vy``. Stable regions retain a gate near one;
    unstable regions smoothly fall back toward the model.
    """
    median_window = _validated_odd_window(
        median_window, "motion_median_window", minimum=1
    )
    values = np.asarray(motion_raw, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"motion_raw must have shape (n, 3), got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("motion_raw contains non-finite values")
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("confidence_tau must be finite and positive")
    minimum = _validated_weight(minimum, "confidence_minimum")

    center = robustify_motion(values, median_window)
    mad = median_filter(
        np.abs(values - center), size=(median_window, 1), mode="nearest"
    )
    dispersion = np.linalg.norm(1.4826 * mad[:, :2], axis=1)
    gate = minimum + (1.0 - minimum) * np.exp(-((dispersion / tau) ** 2))
    return center, dispersion, gate


def smooth_velocity_per_axis(
    values: np.ndarray, horizontal_window: int = 31, vertical_window: int = 37
) -> np.ndarray:
    """Savitzky-Golay smooth one sequence with separate horizontal/vz widths."""
    horizontal_window = _validated_odd_window(
        horizontal_window, "horizontal_smooth_window", minimum=3
    )
    vertical_window = _validated_odd_window(
        vertical_window, "vertical_smooth_window", minimum=3
    )
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"values must have shape (n, 3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("values contain non-finite entries")

    result = array.copy()
    for axis, requested in enumerate(
        (horizontal_window, horizontal_window, vertical_window)
    ):
        count = array.shape[0]
        width = min(requested, count if count % 2 else count - 1)
        if width >= 3:
            result[:, axis] = savgol_filter(
                array[:, axis], width, polyorder=2, mode="interp"
            )
    return result


def _distribution(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p10": float(np.quantile(array, 0.10)),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "min": float(array.min()),
        "max": float(array.max()),
        "fraction_below_0p9": float(np.mean(array < 0.9)),
    }


def confidence_blend_submission(
    submission: dict,
    split_dir: Path,
    motion_median_window: int = 17,
    confidence_tau: float = 20.0,
    confidence_minimum: float = 0.25,
    horizontal_smooth_window: int = 31,
    vertical_smooth_window: int = 37,
    motion_window: float = 0.2,
    focal_length: float = 241.4,
    motion_cap: float = 200.0,
    weight_h_high: float = 0.95,
    quality_window_sec: float = 0.5,
    quality_log_floor: float = 3000.0,
    weight_vz: float = 0.5,
    physical_vz_smooth_window: int = 51,
) -> tuple[dict[str, dict[str, list[float]]], dict]:
    """Return the confidence-gated submission and complete diagnostics."""
    motion_median_window = _validated_odd_window(
        motion_median_window, "motion_median_window", minimum=1
    )
    horizontal_smooth_window = _validated_odd_window(
        horizontal_smooth_window, "horizontal_smooth_window", minimum=3
    )
    vertical_smooth_window = _validated_odd_window(
        vertical_smooth_window, "vertical_smooth_window", minimum=3
    )
    physical_vz_smooth_window = _validated_odd_window(
        physical_vz_smooth_window, "physical_vz_smooth_window", minimum=3
    )
    confidence_minimum = _validated_weight(
        confidence_minimum, "confidence_minimum"
    )
    weight_h_high = _validated_weight(weight_h_high, "weight_h_high")
    weight_vz = _validated_weight(weight_vz, "weight_vz")
    for value, name in (
        (confidence_tau, "confidence_tau"),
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
    per_sequence: dict[str, dict] = {}
    all_gate = []
    all_dispersion = []
    all_weight = []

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
        motion_robust, dispersion, gate = motion_confidence_gate(
            motion_raw,
            median_window=motion_median_window,
            tau=confidence_tau,
            minimum=confidence_minimum,
        )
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
        horizontal_weight = weight_h_high * quality * gate
        fused = fuse_sequence_arrays(
            model, motion_robust, physical_vz, horizontal_weight, weight_vz
        )
        output = smooth_velocity_per_axis(
            fused,
            horizontal_window=horizontal_smooth_window,
            vertical_window=vertical_smooth_window,
        )
        result[sequence_id] = {
            axis: output[:, axis_index].astype(float).tolist()
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        }
        per_sequence[sequence_id] = {
            "n_timestamps": count,
            "quality": _distribution(quality),
            "confidence_gate": _distribution(gate),
            "raw_motion_dispersion": _distribution(dispersion),
            "horizontal_weight": _distribution(horizontal_weight),
            "motion_raw": _jump_diagnostics(motion_raw),
            "motion_robust": _jump_diagnostics(motion_robust),
            "fused": _jump_diagnostics(fused),
            "output": _jump_diagnostics(output),
            "output_max_absolute_shift_vs_model": {
                axis: float(
                    np.max(np.abs(output[:, axis_index] - model[:, axis_index]))
                )
                for axis_index, axis in enumerate(VELOCITY_KEYS)
            },
        }
        all_gate.append(gate)
        all_dispersion.append(dispersion)
        all_weight.append(horizontal_weight)

    validate_submission(result, expected_lengths)
    diagnostics = {
        "global": {
            "confidence_gate": _distribution(np.concatenate(all_gate)),
            "raw_motion_dispersion": _distribution(
                np.concatenate(all_dispersion)
            ),
            "horizontal_weight": _distribution(np.concatenate(all_weight)),
        },
        "per_sequence": per_sequence,
    }
    return result, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub-json", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--motion-median-window", type=int, default=17)
    parser.add_argument("--confidence-tau", type=float, default=20.0)
    parser.add_argument("--confidence-minimum", type=float, default=0.25)
    parser.add_argument("--horizontal-smooth-window", type=int, default=31)
    parser.add_argument("--vertical-smooth-window", type=int, default=37)
    parser.add_argument("--motion-window", type=float, default=0.2)
    parser.add_argument("--focal-length", type=float, default=241.4)
    parser.add_argument("--motion-cap", type=float, default=200.0)
    parser.add_argument("--weight-h-high", type=float, default=0.95)
    parser.add_argument("--quality-window-sec", type=float, default=0.5)
    parser.add_argument("--quality-log-floor", type=float, default=3000.0)
    parser.add_argument("--weight-vz", type=float, default=0.5)
    parser.add_argument("--physical-vz-smooth-window", type=int, default=51)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()

    submission = load_submission(args.sub_json)
    split_dir = args.dataset_root / args.split
    start = perf_counter()
    output, diagnostics = confidence_blend_submission(
        submission,
        split_dir,
        motion_median_window=args.motion_median_window,
        confidence_tau=args.confidence_tau,
        confidence_minimum=args.confidence_minimum,
        horizontal_smooth_window=args.horizontal_smooth_window,
        vertical_smooth_window=args.vertical_smooth_window,
        motion_window=args.motion_window,
        focal_length=args.focal_length,
        motion_cap=args.motion_cap,
        weight_h_high=args.weight_h_high,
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
        "method": "raw_motion_dispersion_confidence_gate",
        "evidence_boundary": (
            "Deterministic candidate only; no platform score is claimed."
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
            "confidence_signal": "horizontal_norm_of_1p4826_rolling_raw_motion_mad",
            "confidence_tau": args.confidence_tau,
            "confidence_minimum": args.confidence_minimum,
            "horizontal_smooth_window": args.horizontal_smooth_window,
            "vertical_smooth_window": args.vertical_smooth_window,
            "motion_window_sec": args.motion_window,
            "focal_length_px": args.focal_length,
            "motion_cap": args.motion_cap,
            "horizontal_weight_high": args.weight_h_high,
            "quality_window_sec": args.quality_window_sec,
            "quality_log_floor": args.quality_log_floor,
            "physical_vz_weight": args.weight_vz,
            "physical_vz_smooth_window": args.physical_vz_smooth_window,
            "random_state": args.random_state,
        },
        "operation_order": (
            "model SG43 -> raw motion -> median17 and rolling MAD gate -> "
            "quality*confidence horizontal blend -> physical vz blend -> "
            "horizontal SG31 and vertical SG37"
        ),
        "sequence_count": len(output),
        "timestamp_count": sum(len(row["vz"]) for row in output.values()),
        "diagnostics": diagnostics,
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
    print(
        "gate_distribution="
        + json.dumps(diagnostics["global"]["confidence_gate"])
    )


if __name__ == "__main__":
    main()
