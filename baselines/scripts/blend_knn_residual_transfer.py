"""Apply distance-gated trajectory-neighbor residual transfer.

The input submission is the existing confidence-gated physics blend. A
training-only residual library is built with the same full LightGBM model and
post-processing chain. Test sequences use only legal event/range/visible-IMU
descriptors to select a training neighbor. Only the low-frequency horizontal
residual is transferred, with correction suppressed outside library coverage.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.blend_motion_physics_confidence import (
    motion_confidence_gate,
    smooth_velocity_per_axis,
)
from scripts.evaluate_motion_confidence_gate import _auxiliary_arrays, _fuse
from scripts.evaluate_postblend_smoothing import _event_counts
from src.data.io import load_sequence
from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig
from src.models.smoothing import smooth_velocity_sequences
from src.validation.cv import _altitude_weights
from src.validation.submission import (
    VELOCITY_KEYS,
    expected_submission_lengths,
    load_submission,
    validate_submission,
)


SOURCE_FILES = (
    "scripts/blend_knn_residual_transfer.py",
    "scripts/blend_motion_physics_confidence.py",
    "scripts/evaluate_motion_confidence_gate.py",
    "scripts/evaluate_postblend_smoothing.py",
    "src/data/io.py",
    "src/models/baseline_regressor.py",
    "src/models/smoothing.py",
    "src/validation/cv.py",
    "src/validation/submission.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {relative: _sha256(ROOT / relative) for relative in SOURCE_FILES}


def model_config() -> BaselineRegressorConfig:
    return BaselineRegressorConfig(
        model_type="lightgbm",
        n_estimators=500,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
        lgbm_learning_rate=0.03,
        lgbm_num_leaves=31,
        lgbm_min_child_samples=40,
        lgbm_reg_alpha=0.0,
        lgbm_reg_lambda=1.0,
    )


def visible_sequence_descriptor(seq) -> np.ndarray:
    """Return the validated whole-sequence descriptor used for neighbor search."""
    counts = _event_counts(seq)
    ranges = np.interp(
        seq.timestamps_sec, seq.range_meter[:, 0], seq.range_meter[:, 1]
    )
    range_rate = np.gradient(ranges, seq.timestamps_sec)
    visible = np.column_stack(
        [
            ranges,
            range_rate,
            np.log1p(counts),
            seq.traj[:, 6:9],
            seq.traj[:, 9:12],
        ]
    )
    indices = np.linspace(0, len(seq.timestamps_sec) - 1, 16).round().astype(int)
    summary = _descriptor_summary(seq, counts)
    descriptor = np.concatenate([summary, visible[indices].reshape(-1)])
    if not np.all(np.isfinite(descriptor)):
        raise ValueError(f"non-finite descriptor for sequence {seq.sequence_id}")
    return descriptor


def _descriptor_summary(seq, counts: np.ndarray) -> np.ndarray:
    duration = max(float(seq.timestamps_sec[-1] - seq.timestamps_sec[0]), 1e-9)
    range_values = np.asarray(seq.range_meter[:, 1], dtype=np.float64)
    attitude = np.asarray(seq.traj[:, 6:9], dtype=np.float64)
    body_rate = np.asarray(seq.traj[:, 9:12], dtype=np.float64)
    return np.asarray(
        [
            np.log1p(seq.events_t_sec.size / duration),
            np.log1p(seq.events_t_sec.size),
            duration,
            np.log1p(np.median(counts)),
            np.log1p(np.quantile(counts, 0.1)),
            np.log1p(np.quantile(counts, 0.9)),
            float(np.nanmedian(range_values)),
            float(np.nanmin(range_values)),
            float(np.nanmax(range_values)),
            float(np.mean(np.linalg.norm(attitude, axis=1))),
            float(np.max(np.linalg.norm(attitude, axis=1))),
            float(np.mean(np.linalg.norm(body_rate, axis=1))),
            float(np.max(np.linalg.norm(body_rate, axis=1))),
        ],
        dtype=np.float64,
    )


def final_training_chain(
    raw_prediction: np.ndarray,
    groups: np.ndarray,
    motion: np.ndarray,
    physical_vz: np.ndarray,
    event_quality: np.ndarray,
) -> np.ndarray:
    model = smooth_velocity_sequences(raw_prediction, groups, window=43)
    robust_motion = np.empty_like(motion)
    raw_gate = np.empty(motion.shape[0], dtype=np.float64)
    for sequence_id in np.unique(groups):
        mask = groups == sequence_id
        robust_motion[mask], _, raw_gate[mask] = motion_confidence_gate(
            motion[mask], median_window=17, tau=20.0, minimum=0.25
        )
    result = _fuse(
        model,
        robust_motion,
        physical_vz,
        0.95 * event_quality * raw_gate,
    )
    for sequence_id in np.unique(groups):
        mask = groups == sequence_id
        result[mask] = smooth_velocity_per_axis(
            result[mask], horizontal_window=31, vertical_window=37
        )
    return result


def build_residual_library(
    feature_cache: Path,
    dataset_root: Path,
    motion_cache: Path,
    residual_smooth_window: int = 61,
) -> dict[str, np.ndarray]:
    with np.load(feature_cache, allow_pickle=False) as data:
        expected = {"x", "y", "altitude", "groups", "metadata_json"}
        if set(data.files) != expected:
            raise ValueError(
                f"feature cache keys differ: expected={sorted(expected)}, "
                f"actual={sorted(data.files)}"
            )
        x = np.asarray(data["x"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64)
        altitude = np.asarray(data["altitude"], dtype=np.float64)
        groups = np.asarray(data["groups"])
    sequence_ids = np.unique(groups)
    if x.shape[0] != y.shape[0] or y.shape != (groups.size, 3):
        raise ValueError("feature cache arrays have incompatible shapes")

    model = BaselineRegressor(model_config())
    weights = _altitude_weights(altitude, weight_exponent=2.0)
    model.fit(x, y, sample_weight=weights)
    raw_prediction = model.predict(x)
    motion, physical_vz, event_quality = _auxiliary_arrays(
        dataset_root, groups, motion_cache
    )
    training_prediction = final_training_chain(
        raw_prediction, groups, motion, physical_vz, event_quality
    )
    residual = np.stack(
        [y[groups == value] - training_prediction[groups == value] for value in sequence_ids]
    )
    residual_smooth = savgol_filter(
        residual, residual_smooth_window, 2, axis=1, mode="interp"
    )
    descriptors = np.vstack(
        [
            visible_sequence_descriptor(
                load_sequence(dataset_root / "train" / f"{int(value):04d}.npz")
            )
            for value in sequence_ids
        ]
    )
    return {
        "sequence_ids": sequence_ids.astype(np.int64),
        "descriptors": descriptors,
        "residual_raw": residual,
        "residual_smooth": residual_smooth,
        "training_prediction": np.stack(
            [training_prediction[groups == value] for value in sequence_ids]
        ),
    }


def save_residual_library(path: Path, library: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **library)


def load_residual_library(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        expected = {
            "sequence_ids",
            "descriptors",
            "residual_raw",
            "residual_smooth",
            "training_prediction",
        }
        if set(data.files) != expected:
            raise ValueError(
                f"residual library keys differ: expected={sorted(expected)}, "
                f"actual={sorted(data.files)}"
            )
        return {key: np.asarray(data[key]) for key in expected}


def standardized_distances(
    train_descriptors: np.ndarray, target_descriptor: np.ndarray
) -> np.ndarray:
    center = train_descriptors.mean(axis=0)
    scale = train_descriptors.std(axis=0)
    usable = scale > 1e-9
    if not np.any(usable):
        return np.zeros(train_descriptors.shape[0], dtype=np.float64)
    train_normalized = (
        train_descriptors[:, usable] - center[usable]
    ) / scale[usable]
    target_normalized = (
        target_descriptor[usable] - center[usable]
    ) / scale[usable]
    return np.sqrt(np.mean((train_normalized - target_normalized) ** 2, axis=1))


def distance_gate(
    distance_value: float,
    start: float = 0.75,
    width: float = 0.5,
    floor: float = 0.0,
) -> float:
    if not np.isfinite(distance_value) or distance_value < 0.0:
        raise ValueError("distance must be finite and non-negative")
    if not np.isfinite(start) or start < 0.0:
        raise ValueError("distance gate start must be finite and non-negative")
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("distance gate width must be finite and positive")
    if not np.isfinite(floor) or floor < 0.0 or floor > 1.0:
        raise ValueError("distance gate floor must be within [0, 1]")
    excess = max(distance_value - start, 0.0)
    return float(floor + (1.0 - floor) * np.exp(-((excess / width) ** 2)))


def apply_residual_transfer(
    submission: dict,
    split_dir: Path,
    library: dict[str, np.ndarray],
    residual_scale: float = 0.75,
    distance_start: float = 0.75,
    distance_width: float = 0.5,
    distance_floor: float = 0.0,
) -> tuple[dict[str, dict[str, list[float]]], dict]:
    if not np.isfinite(residual_scale) or residual_scale < 0.0:
        raise ValueError("residual_scale must be finite and non-negative")
    expected_lengths = expected_submission_lengths(split_dir)
    lengths = validate_submission(submission, expected_lengths)
    sequence_ids = np.asarray(library["sequence_ids"], dtype=np.int64)
    descriptors = np.asarray(library["descriptors"], dtype=np.float64)
    templates = np.asarray(library["residual_smooth"], dtype=np.float64)
    if descriptors.shape[0] != sequence_ids.size:
        raise ValueError("descriptor count must match library sequence count")
    if templates.shape[:2] != (sequence_ids.size, 120) or templates.shape[2] != 3:
        raise ValueError(f"unexpected residual template shape: {templates.shape}")

    result: dict[str, dict[str, list[float]]] = {}
    per_sequence: dict[str, dict] = {}
    all_distances = []
    all_gates = []
    all_effective_scales = []
    for sequence_id in sorted(lengths, key=lambda value: (len(value), value)):
        seq = load_sequence(split_dir / f"{int(sequence_id):04d}.npz")
        descriptor = visible_sequence_descriptor(seq)
        distances = standardized_distances(descriptors, descriptor)
        neighbor_index = int(np.argmin(distances))
        nearest_distance = float(distances[neighbor_index])
        gate = distance_gate(
            nearest_distance, distance_start, distance_width, distance_floor
        )
        effective_scale = residual_scale * gate
        baseline = np.column_stack(
            [
                np.asarray(submission[sequence_id][axis], dtype=np.float64)
                for axis in VELOCITY_KEYS
            ]
        )
        if baseline.shape[0] != templates.shape[1]:
            raise ValueError(
                f"sequence {sequence_id} length {baseline.shape[0]} differs from "
                f"template length {templates.shape[1]}"
            )
        correction = effective_scale * templates[neighbor_index]
        output = baseline.copy()
        output[:, :2] += correction[:, :2]
        result[sequence_id] = {
            axis: output[:, axis_index].tolist()
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        }
        per_sequence[sequence_id] = {
            "neighbor_sequence_id": int(sequence_ids[neighbor_index]),
            "nearest_distance": nearest_distance,
            "distance_gate": gate,
            "effective_residual_scale": effective_scale,
            "horizontal_correction_rmse": float(
                np.sqrt(np.mean(correction[:, :2] ** 2))
            ),
            "horizontal_correction_max_abs": float(
                np.max(np.abs(correction[:, :2]))
            ),
        }
        all_distances.append(nearest_distance)
        all_gates.append(gate)
        all_effective_scales.append(effective_scale)

    validate_submission(result, expected_lengths)
    diagnostics = {
        "per_sequence": per_sequence,
        "global": {
            "nearest_distance": _distribution(np.asarray(all_distances)),
            "distance_gate": _distribution(np.asarray(all_gates)),
            "effective_residual_scale": _distribution(
                np.asarray(all_effective_scales)
            ),
        },
    }
    return result, diagnostics


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub-json", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=Path("outputs/runs/event_encoder_pretrain/frames_cache_f241.npz"),
    )
    parser.add_argument(
        "--motion-cache",
        type=Path,
        default=Path("outputs/analysis/motion_field_win0.2_f241_20260812.npz"),
    )
    parser.add_argument("--residual-library", type=Path)
    parser.add_argument("--output-library", type=Path)
    parser.add_argument("--residual-scale", type=float, default=0.75)
    parser.add_argument("--distance-start", type=float, default=0.75)
    parser.add_argument("--distance-width", type=float, default=0.5)
    parser.add_argument("--distance-floor", type=float, default=0.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()

    np.random.seed(args.random_state)
    started = perf_counter()
    if args.residual_library is not None:
        library = load_residual_library(args.residual_library)
        library_path = args.residual_library
        library_built = False
    else:
        library = build_residual_library(
            args.feature_cache, args.dataset_root, args.motion_cache
        )
        library_path = args.output_library
        library_built = True
        if library_path is None:
            raise ValueError(
                "--output-library is required when --residual-library is omitted"
            )
        save_residual_library(library_path, library)

    submission = load_submission(args.sub_json)
    output, diagnostics = apply_residual_transfer(
        submission,
        args.dataset_root / args.split,
        library,
        residual_scale=args.residual_scale,
        distance_start=args.distance_start,
        distance_width=args.distance_width,
        distance_floor=args.distance_floor,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, ensure_ascii=False), encoding="utf-8"
    )
    output_sha256 = _sha256(args.output_json)
    metadata_path = args.metadata_json or args.output_json.with_suffix(".meta.json")
    metadata = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "distance_gated_trajectory_neighbor_low_frequency_residual_transfer",
        "evidence_boundary": (
            "Deterministic candidate. Test correction uses only events, range, "
            "traj columns 6:12, the input prediction, and training labels. No "
            "platform score is claimed."
        ),
        "input_submission": str(args.sub_json),
        "input_sha256": _sha256(args.sub_json),
        "output_submission": str(args.output_json),
        "output_sha256": output_sha256,
        "residual_library": str(library_path),
        "residual_library_sha256": _sha256(library_path),
        "residual_library_built_in_this_run": library_built,
        "feature_cache": str(args.feature_cache),
        "feature_cache_sha256": _sha256(args.feature_cache),
        "motion_cache": str(args.motion_cache),
        "motion_cache_sha256": _sha256(args.motion_cache),
        "configuration": {
            "model": vars(model_config()),
            "weight_exponent": 2.0,
            "training_final_chain": (
                "model SG43 -> motion median17 raw-MAD gate -> wh0.95 -> "
                "physical vz0.5 -> horizontal SG31 and vertical SG37"
            ),
            "descriptor": (
                "summary plus 16 samples of range, range_rate, log event count, "
                "attitude, and body rate"
            ),
            "neighbor_count": 1,
            "residual_smooth_window": 61,
            "corrected_axes": ["vx", "vy"],
            "residual_scale": args.residual_scale,
            "distance_gate_start": args.distance_start,
            "distance_gate_width": args.distance_width,
            "distance_gate_floor": args.distance_floor,
            "random_state": args.random_state,
        },
        "diagnostics": diagnostics,
        "sequence_count": len(output),
        "timestamp_count": sum(len(row["vz"]) for row in output.values()),
        "runtime": {
            "seconds": perf_counter() - started,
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
    print(f"library={library_path}")
    print(f"metadata={metadata_path}")
    print(
        "test_distance_distribution="
        + json.dumps(diagnostics["global"]["nearest_distance"])
    )
    print(
        "test_gate_distribution="
        + json.dumps(diagnostics["global"]["distance_gate"])
    )


if __name__ == "__main__":
    main()
