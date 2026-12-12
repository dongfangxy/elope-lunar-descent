"""Reconstruct and evaluate post-blend smoothing on the f241 OOF chain."""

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
from scipy.ndimage import median_filter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import load_sequence
from src.features.window_features import _smooth_altitude_vz
from src.models.smoothing import smooth_velocity_sequences
from src.validation.metrics import normalized_velocity_score


SOURCE_FILES = (
    "scripts/evaluate_postblend_smoothing.py",
    "src/data/io.py",
    "src/features/window_features.py",
    "src/models/smoothing.py",
    "src/validation/metrics.py",
)
DESCRIPTOR_NAMES = (
    "log_event_rate",
    "log_event_count",
    "duration_sec",
    "log_window_count_median",
    "log_window_count_p10",
    "log_window_count_p90",
    "range_median",
    "range_min",
    "range_max",
    "attitude_norm_mean",
    "attitude_norm_max",
    "body_rate_norm_mean",
    "body_rate_norm_max",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: _sha256(ROOT / relative_path)
        for relative_path in SOURCE_FILES
    }


def _event_counts(seq, window_sec: float = 0.5) -> np.ndarray:
    left = np.searchsorted(
        seq.events_t_sec, seq.timestamps_sec - window_sec, side="left"
    )
    right = np.searchsorted(seq.events_t_sec, seq.timestamps_sec, side="left")
    return (right - left).astype(np.float64)


def _domain_descriptor(path: Path) -> tuple[int, np.ndarray]:
    seq = load_sequence(path)
    duration = max(float(seq.timestamps_sec[-1] - seq.timestamps_sec[0]), 1e-9)
    counts = _event_counts(seq)
    range_values = np.asarray(seq.range_meter[:, 1], dtype=np.float64)
    attitude = np.asarray(seq.traj[:, 6:9], dtype=np.float64)
    body_rate = np.asarray(seq.traj[:, 9:12], dtype=np.float64)
    descriptor = np.asarray(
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
    if not np.all(np.isfinite(descriptor)):
        raise ValueError(f"Non-finite domain descriptor for {path}")
    return int(seq.sequence_id), descriptor


def _domain_weights(
    train_dir: Path, test_dir: Path, train_ids: np.ndarray
) -> tuple[np.ndarray, dict]:
    train_rows = [_domain_descriptor(path) for path in sorted(train_dir.glob("*.npz"))]
    test_rows = [_domain_descriptor(path) for path in sorted(test_dir.glob("*.npz"))]
    descriptor_by_id = {sequence_id: values for sequence_id, values in train_rows}
    train_x = np.vstack([descriptor_by_id[int(sequence_id)] for sequence_id in train_ids])
    test_x = np.vstack([values for _, values in test_rows])

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, random_state=42, max_iter=5000),
    )
    classifier.fit(
        np.vstack([train_x, test_x]),
        np.concatenate([np.zeros(len(train_x)), np.ones(len(test_x))]),
    )
    probability_test = classifier.predict_proba(train_x)[:, 1]
    raw = (
        probability_test
        / np.maximum(1.0 - probability_test, 1e-9)
        * len(train_x)
        / len(test_x)
    )
    weights = np.clip(raw, 0.25, 4.0)
    weights /= weights.mean()
    details = {
        "method": "train_vs_test_logistic_density_ratio_heuristic",
        "note": (
            "Uses only legal event/range/visible-IMU sequence descriptors. "
            "This is a sensitivity analysis, not an official metric."
        ),
        "random_state": 42,
        "logistic_c": 0.1,
        "raw_weight_clip": [0.25, 4.0],
        "descriptor_names": list(DESCRIPTOR_NAMES),
        "per_sequence": [
            {
                "sequence_id": int(sequence_id),
                "probability_test": float(probability),
                "raw_weight": float(raw_weight),
                "normalized_weight": float(weight),
            }
            for sequence_id, probability, raw_weight, weight in zip(
                train_ids, probability_test, raw, weights, strict=True
            )
        ],
    }
    return weights, details


def _load_motion(path: Path, sequence_ids: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        expected = {f"s{int(sequence_id)}" for sequence_id in sequence_ids}
        if set(data.files) != expected:
            raise ValueError(
                f"Motion cache keys differ: expected={sorted(expected)}, "
                f"actual={sorted(data.files)}"
            )
        return np.vstack([data[f"s{int(sequence_id)}"] for sequence_id in sequence_ids])


def _sequence_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    sequence_ids: np.ndarray,
) -> np.ndarray:
    return np.asarray(
        [
            normalized_velocity_score(
                y_true[groups == sequence_id],
                y_pred[groups == sequence_id],
                altitude[groups == sequence_id],
                groups[groups == sequence_id],
            )
            for sequence_id in sequence_ids
        ],
        dtype=np.float64,
    )


def _fuse(
    model_prediction: np.ndarray,
    motion: np.ndarray,
    physical_vz: np.ndarray,
    quality: np.ndarray,
) -> np.ndarray:
    weight_h = 0.85 * quality
    prediction = model_prediction.copy()
    prediction[:, :2] = (
        weight_h[:, None] * motion[:, :2]
        + (1.0 - weight_h[:, None]) * model_prediction[:, :2]
    )
    prediction[:, 2] = 0.5 * physical_vz + 0.5 * model_prediction[:, 2]
    return prediction


def _median_then_smooth(
    prediction: np.ndarray,
    groups: np.ndarray,
    median_window: int,
    smooth_window: int,
) -> np.ndarray:
    robust = prediction.copy()
    if median_window > 1:
        for sequence_id in np.unique(groups):
            mask = groups == sequence_id
            robust[mask] = median_filter(
                prediction[mask], size=(median_window, 1), mode="nearest"
            )
    return smooth_velocity_sequences(robust, groups, smooth_window)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument(
        "--model-oof",
        type=Path,
        default=Path("outputs/analysis/cv_window05_f241_20260812.npz"),
    )
    parser.add_argument(
        "--motion-cache",
        type=Path,
        default=Path("outputs/analysis/motion_field_win0.2_f241_20260812.npz"),
    )
    parser.add_argument("--windows", type=int, nargs="+", default=[21, 31, 43])
    parser.add_argument("--median-windows", type=int, nargs="+", default=[1, 3, 5, 7])
    parser.add_argument("--selected-window", type=int, default=31)
    parser.add_argument("--selected-median-window", type=int, default=1)
    parser.add_argument("--observed-platform-score", type=float, default=0.009188)
    parser.add_argument("--first-place-score", type=float, default=0.0069165746944072895)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/analysis/postblend_smoothing_screen_20260813.json"),
    )
    args = parser.parse_args()

    start = perf_counter()
    windows = [int(window) for window in args.windows]
    median_windows = [int(window) for window in args.median_windows]
    if any(window < 3 or window % 2 == 0 for window in windows):
        raise ValueError("windows must contain odd integers >= 3")
    if args.selected_window not in windows:
        raise ValueError("selected-window must be included in windows")
    if any(window < 1 or window % 2 == 0 for window in median_windows):
        raise ValueError("median-windows must contain odd integers >= 1")
    if args.selected_median_window not in median_windows:
        raise ValueError("selected-median-window must be included in median-windows")

    with np.load(args.model_oof, allow_pickle=False) as data:
        required = {"y_true", "y_pred", "altitude", "groups"}
        if set(data.files) != required:
            raise ValueError(
                f"OOF keys differ: expected={sorted(required)}, actual={sorted(data.files)}"
            )
        y_true = np.asarray(data["y_true"], dtype=np.float64)
        raw_model = np.asarray(data["y_pred"], dtype=np.float64)
        altitude = np.asarray(data["altitude"], dtype=np.float64)
        groups = np.asarray(data["groups"])

    sequence_ids = np.unique(groups)
    motion = _load_motion(args.motion_cache, sequence_ids)
    physical_vz_rows = []
    quality_rows = []
    event_count_rows = []
    for sequence_id in sequence_ids:
        seq = load_sequence(
            args.dataset_root / "train" / f"{int(sequence_id):04d}.npz"
        )
        counts = _event_counts(seq)
        physical_vz_rows.append(_smooth_altitude_vz(seq, window=51))
        event_count_rows.append(counts)
        quality_rows.append(
            np.minimum(1.0, np.log1p(counts) / np.log1p(3000.0))
        )
    physical_vz = np.concatenate(physical_vz_rows)
    quality = np.concatenate(quality_rows)
    event_counts = np.concatenate(event_count_rows)

    model_s43 = smooth_velocity_sequences(raw_model, groups, window=43)
    deployed_proxy = _fuse(model_s43, motion, physical_vz, quality)
    raw_fused = _fuse(raw_model, motion, physical_vz, quality)
    old_record_reproduction = smooth_velocity_sequences(raw_fused, groups, window=43)

    domain_weights, domain_details = _domain_weights(
        args.dataset_root / "train",
        args.dataset_root / "test",
        sequence_ids,
    )
    baseline_sequence_scores = _sequence_scores(
        y_true, deployed_proxy, altitude, groups, sequence_ids
    )
    variants = []
    predictions = {}
    for median_window in median_windows:
        for window in windows:
            prediction = _median_then_smooth(
                deployed_proxy, groups, median_window, window
            )
            predictions[(median_window, window)] = prediction
            scores = _sequence_scores(y_true, prediction, altitude, groups, sequence_ids)
            variants.append(
                {
                "median_window": median_window,
                "smooth_window": window,
                "equal_sequence_score": float(scores.mean()),
                "domain_weighted_score": float(
                    np.average(scores, weights=domain_weights)
                ),
                "worst_four_sequence_mean": float(np.mean(np.sort(scores)[-4:])),
                "improved_sequence_count": int(np.sum(scores < baseline_sequence_scores)),
                "degraded_sequence_count": int(np.sum(scores > baseline_sequence_scores)),
                "median_relative_sequence_change": float(
                    np.median((scores - baseline_sequence_scores) / baseline_sequence_scores)
                ),
                }
            )

    selected_prediction = predictions[
        (args.selected_median_window, args.selected_window)
    ]
    selected_sequence_scores = _sequence_scores(
        y_true, selected_prediction, altitude, groups, sequence_ids
    )
    selected_score = float(selected_sequence_scores.mean())
    deployed_score = float(baseline_sequence_scores.mean())
    transfer_ratio = float(args.observed_platform_score / deployed_score)

    per_sequence = []
    quality_by_sequence = []
    for sequence_id, before, after in zip(
        sequence_ids, baseline_sequence_scores, selected_sequence_scores, strict=True
    ):
        mask = groups == sequence_id
        quality_mean = float(quality[mask].mean())
        quality_by_sequence.append((int(sequence_id), quality_mean))
        per_sequence.append(
            {
                "sequence_id": int(sequence_id),
                "event_count_0p5_mean": float(event_counts[mask].mean()),
                "quality_mean": quality_mean,
                "before_score": float(before),
                "after_score": float(after),
                "relative_change": float((after - before) / before),
            }
        )

    phase_results = []
    point_index = np.empty(groups.shape[0], dtype=np.int64)
    for sequence_id in sequence_ids:
        mask = groups == sequence_id
        point_index[mask] = np.arange(int(mask.sum()))
    for start_index, stop_index in ((0, 30), (30, 60), (60, 90), (90, 120)):
        mask = (point_index >= start_index) & (point_index < stop_index)
        phase_results.append(
            {
                "start_index": start_index,
                "stop_index": stop_index,
                "before_score": normalized_velocity_score(
                    y_true[mask], deployed_proxy[mask], altitude[mask], groups[mask]
                ),
                "after_score": normalized_velocity_score(
                    y_true[mask],
                    selected_prediction[mask],
                    altitude[mask],
                    groups[mask],
                ),
            }
        )

    sparsity_results = []
    sorted_by_quality = [
        sequence_id for sequence_id, _ in sorted(quality_by_sequence, key=lambda row: row[1])
    ]
    for count in (4, 8, 12):
        sparse_ids = sorted_by_quality[:count]
        mask = np.isin(groups, sparse_ids)
        sparsity_results.append(
            {
                "count": count,
                "sequence_ids": sparse_ids,
                "before_score": normalized_velocity_score(
                    y_true[mask], deployed_proxy[mask], altitude[mask], groups[mask]
                ),
                "after_score": normalized_velocity_score(
                    y_true[mask],
                    selected_prediction[mask],
                    altitude[mask],
                    groups[mask],
                ),
            }
        )

    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric_name": "normalized_velocity_error",
        "evidence_boundary": (
            "All reported validation values are local grouped OOF or heuristic "
            "domain-weighted sensitivity values, except observed_platform_score."
        ),
        "configuration": {
            "model_pre_smooth_window": 43,
            "motion_window_sec": 0.2,
            "motion_focal_px": 241.4,
            "horizontal_weight_low": 0.0,
            "horizontal_weight_high": 0.85,
            "quality_log_floor": 3000.0,
            "physical_vz_smooth_window": 51,
            "physical_vz_weight": 0.5,
            "post_smooth_windows": windows,
            "median_filter_windows": median_windows,
            "selected_post_smooth_window": args.selected_window,
            "selected_median_filter_window": args.selected_median_window,
            "random_state": 42,
        },
        "provenance_audit": {
            "recorded_0p006899_reproduction_score": normalized_velocity_score(
                y_true, old_record_reproduction, altitude, groups
            ),
            "recorded_0p006899_actual_order": (
                "raw model OOF -> physics blend -> all-axis SG43"
            ),
            "platform_submission_actual_order": (
                "model SG43 -> physics blend; no post-blend smoothing"
            ),
            "platform_submission_proxy_score": deployed_score,
            "interpretation": (
                "The historical 0.006899 value is reproducible, but it does not "
                "match the operation order of the submitted 0.009188 JSON."
            ),
        },
        "variants": variants,
        "selected": {
            "median_window": args.selected_median_window,
            "smooth_window": args.selected_window,
            "score": selected_score,
            "relative_improvement_vs_submission_proxy": float(
                (selected_score - deployed_score) / deployed_score
            ),
            "observed_platform_score_of_input": args.observed_platform_score,
            "input_platform_transfer_ratio_vs_proxy": transfer_ratio,
            "projected_platform_score_if_ratio_is_unchanged": float(
                selected_score * transfer_ratio
            ),
            "first_place_score": args.first_place_score,
            "projection_warning": (
                "The projected score is not a platform result and cannot prove first place."
            ),
        },
        "per_sequence": per_sequence,
        "phase_results": phase_results,
        "sparsity_results": sparsity_results,
        "domain_weighting": domain_details,
        "inputs": {
            "model_oof": str(args.model_oof),
            "model_oof_sha256": _sha256(args.model_oof),
            "motion_cache": str(args.motion_cache),
            "motion_cache_sha256": _sha256(args.motion_cache),
            "dataset_root": str(args.dataset_root.resolve()),
        },
        "runtime": {
            "seconds": perf_counter() - start,
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "numpy": np.__version__,
        },
        "source_sha256": _source_sha256(),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved={args.output_json}")
    print(f"submission_proxy_score={deployed_score:.15f}")
    print(f"selected_score={selected_score:.15f}")
    print(
        "projected_platform_score_if_ratio_is_unchanged="
        f"{selected_score * transfer_ratio:.15f}"
    )


if __name__ == "__main__":
    main()
