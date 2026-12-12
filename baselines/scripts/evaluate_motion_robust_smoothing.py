"""Evaluate motion-only median regularization on the deployed f241 OOF chain."""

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

from scripts.evaluate_postblend_smoothing import (
    _domain_weights,
    _event_counts,
    _load_motion,
    _sequence_scores,
)
from src.data.io import load_sequence
from src.features.window_features import _smooth_altitude_vz
from src.models.smoothing import smooth_velocity_sequences
from src.validation.metrics import normalized_velocity_score


SOURCE_FILES = (
    "scripts/evaluate_motion_robust_smoothing.py",
    "scripts/evaluate_postblend_smoothing.py",
    "scripts/blend_motion_physics_robust.py",
    "src/data/io.py",
    "src/features/window_features.py",
    "src/models/smoothing.py",
    "src/validation/metrics.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: _sha256(ROOT / relative_path)
        for relative_path in SOURCE_FILES
    }


def _validated_windows(values: list[int], name: str, minimum: int) -> list[int]:
    result = []
    for value in values:
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise ValueError(f"{name} must contain odd integers >= {minimum}")
        window = int(value)
        if window < minimum or window % 2 == 0:
            raise ValueError(f"{name} must contain odd integers >= {minimum}")
        result.append(window)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def robustify_motion_by_group(
    motion: np.ndarray, groups: np.ndarray, median_window: int
) -> np.ndarray:
    """Median-filter motion independently for each sequence and axis."""
    median_window = _validated_windows(
        [median_window], "motion_median_window", minimum=1
    )[0]
    values = np.asarray(motion, dtype=np.float64)
    group_values = np.asarray(groups)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"motion must have shape (n, 3), got {values.shape}")
    if group_values.shape != (values.shape[0],):
        raise ValueError("groups length must equal motion length")
    robust = values.copy()
    if median_window == 1:
        return robust
    for sequence_id in np.unique(group_values):
        mask = group_values == sequence_id
        robust[mask] = median_filter(
            values[mask], size=(median_window, 1), mode="nearest"
        )
    return robust


def fuse_arrays(
    model: np.ndarray,
    motion: np.ndarray,
    physical_vz: np.ndarray,
    quality: np.ndarray,
) -> np.ndarray:
    """Apply the established adaptive horizontal and fixed vertical blend."""
    model_values = np.asarray(model, dtype=np.float64)
    motion_values = np.asarray(motion, dtype=np.float64)
    vz_values = np.asarray(physical_vz, dtype=np.float64)
    quality_values = np.asarray(quality, dtype=np.float64)
    if model_values.ndim != 2 or model_values.shape[1] != 3:
        raise ValueError("model must have shape (n, 3)")
    if motion_values.shape != model_values.shape:
        raise ValueError("motion shape must equal model shape")
    if vz_values.shape != (model_values.shape[0],):
        raise ValueError("physical_vz length must equal model length")
    if quality_values.shape != (model_values.shape[0],):
        raise ValueError("quality length must equal model length")
    if np.any((quality_values < 0.0) | (quality_values > 1.0)):
        raise ValueError("quality values must be within [0, 1]")
    prediction = model_values.copy()
    horizontal_weight = 0.85 * quality_values
    prediction[:, :2] = (
        horizontal_weight[:, None] * motion_values[:, :2]
        + (1.0 - horizontal_weight[:, None]) * model_values[:, :2]
    )
    prediction[:, 2] = 0.5 * vz_values + 0.5 * model_values[:, 2]
    return prediction


def build_candidate(
    model_s43: np.ndarray,
    motion: np.ndarray,
    physical_vz: np.ndarray,
    quality: np.ndarray,
    groups: np.ndarray,
    motion_median_window: int,
    post_smooth_window: int,
) -> np.ndarray:
    robust_motion = robustify_motion_by_group(
        motion, groups, motion_median_window
    )
    fused = fuse_arrays(model_s43, robust_motion, physical_vz, quality)
    return smooth_velocity_sequences(fused, groups, post_smooth_window)


def _phase_results(
    y_true: np.ndarray,
    baseline: np.ndarray,
    selected: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
) -> list[dict]:
    point_index = np.empty(groups.shape[0], dtype=np.int64)
    for sequence_id in np.unique(groups):
        mask = groups == sequence_id
        point_index[mask] = np.arange(int(mask.sum()))
    result = []
    for start_index, stop_index in ((0, 30), (30, 60), (60, 90), (90, 120)):
        mask = (point_index >= start_index) & (point_index < stop_index)
        result.append(
            {
                "start_index": start_index,
                "stop_index": stop_index,
                "before_score": normalized_velocity_score(
                    y_true[mask], baseline[mask], altitude[mask], groups[mask]
                ),
                "after_score": normalized_velocity_score(
                    y_true[mask], selected[mask], altitude[mask], groups[mask]
                ),
            }
        )
    return result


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
    parser.add_argument(
        "--motion-median-windows", type=int, nargs="+", default=[1, 9, 13, 15, 17, 21]
    )
    parser.add_argument(
        "--post-smooth-windows", type=int, nargs="+", default=[21, 31]
    )
    parser.add_argument("--selected-motion-median-window", type=int, default=17)
    parser.add_argument("--selected-post-smooth-window", type=int, default=31)
    parser.add_argument("--observed-platform-score", type=float, default=0.009188)
    parser.add_argument("--first-place-score", type=float, default=0.0069165746944072895)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(
            "outputs/analysis/motion_robust_smoothing_screen_20260813.json"
        ),
    )
    args = parser.parse_args()

    start = perf_counter()
    median_windows = _validated_windows(
        args.motion_median_windows, "motion_median_windows", minimum=1
    )
    smooth_windows = _validated_windows(
        args.post_smooth_windows, "post_smooth_windows", minimum=3
    )
    if args.selected_motion_median_window not in median_windows:
        raise ValueError("selected motion median window must be in the scan")
    if args.selected_post_smooth_window not in smooth_windows:
        raise ValueError("selected post smooth window must be in the scan")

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
    deployed_proxy = fuse_arrays(model_s43, motion, physical_vz, quality)
    domain_weights, domain_details = _domain_weights(
        args.dataset_root / "train", args.dataset_root / "test", sequence_ids
    )
    baseline_scores = _sequence_scores(
        y_true, deployed_proxy, altitude, groups, sequence_ids
    )
    deployed_score = float(baseline_scores.mean())

    variants = []
    predictions: dict[tuple[int, int], np.ndarray] = {}
    score_arrays: dict[tuple[int, int], np.ndarray] = {}
    for median_window in median_windows:
        for smooth_window in smooth_windows:
            prediction = build_candidate(
                model_s43,
                motion,
                physical_vz,
                quality,
                groups,
                median_window,
                smooth_window,
            )
            scores = _sequence_scores(
                y_true, prediction, altitude, groups, sequence_ids
            )
            predictions[(median_window, smooth_window)] = prediction
            score_arrays[(median_window, smooth_window)] = scores
            variants.append(
                {
                    "motion_median_window": median_window,
                    "post_smooth_window": smooth_window,
                    "equal_sequence_score": float(scores.mean()),
                    "domain_weighted_score": float(
                        np.average(scores, weights=domain_weights)
                    ),
                    "worst_four_sequence_mean": float(np.mean(np.sort(scores)[-4:])),
                    "improved_sequence_count": int(np.sum(scores < baseline_scores)),
                    "degraded_sequence_count": int(np.sum(scores > baseline_scores)),
                    "median_relative_sequence_change": float(
                        np.median((scores - baseline_scores) / baseline_scores)
                    ),
                }
            )

    selected_key = (
        args.selected_motion_median_window,
        args.selected_post_smooth_window,
    )
    selected_prediction = predictions[selected_key]
    selected_scores = score_arrays[selected_key]
    selected_score = float(selected_scores.mean())
    transfer_ratio = float(args.observed_platform_score / deployed_score)

    per_sequence = []
    quality_order = []
    for sequence_id, before, after in zip(
        sequence_ids, baseline_scores, selected_scores, strict=True
    ):
        mask = groups == sequence_id
        quality_mean = float(quality[mask].mean())
        quality_order.append((int(sequence_id), quality_mean))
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

    sparsity_results = []
    sorted_sparse_ids = [
        sequence_id
        for sequence_id, _ in sorted(quality_order, key=lambda item: item[1])
    ]
    for count in (4, 8, 12):
        sparse_ids = sorted_sparse_ids[:count]
        mask = np.isin(groups, sparse_ids)
        sparsity_results.append(
            {
                "count": count,
                "sequence_ids": sparse_ids,
                "before_score": normalized_velocity_score(
                    y_true[mask], deployed_proxy[mask], altitude[mask], groups[mask]
                ),
                "after_score": normalized_velocity_score(
                    y_true[mask], selected_prediction[mask], altitude[mask], groups[mask]
                ),
            }
        )

    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric_name": "normalized_velocity_error",
        "evidence_boundary": (
            "Validation values are grouped local OOF or heuristic domain-weighted "
            "sensitivity values. No new platform score is reported."
        ),
        "configuration": {
            "operation_order": (
                "model SG43 -> motion-only median -> adaptive physics blend -> all-axis SG"
            ),
            "model_pre_smooth_window": 43,
            "motion_window_sec": 0.2,
            "motion_focal_px": 241.4,
            "motion_cap": 200.0,
            "horizontal_weight_low": 0.0,
            "horizontal_weight_high": 0.85,
            "quality_log_floor": 3000.0,
            "physical_vz_smooth_window": 51,
            "physical_vz_weight": 0.5,
            "motion_median_windows": median_windows,
            "post_smooth_windows": smooth_windows,
            "selected_motion_median_window": args.selected_motion_median_window,
            "selected_post_smooth_window": args.selected_post_smooth_window,
            "random_state": 42,
        },
        "submission_order_audit": {
            "platform_submission_actual_order": (
                "model SG43 -> physics blend; no post-blend smoothing"
            ),
            "platform_submission_proxy_score": deployed_score,
            "observed_platform_score_of_input": args.observed_platform_score,
            "input_platform_transfer_ratio_vs_proxy": transfer_ratio,
        },
        "variants": variants,
        "selected": {
            "motion_median_window": args.selected_motion_median_window,
            "post_smooth_window": args.selected_post_smooth_window,
            "score": selected_score,
            "domain_weighted_score": float(
                np.average(selected_scores, weights=domain_weights)
            ),
            "worst_four_sequence_mean": float(
                np.mean(np.sort(selected_scores)[-4:])
            ),
            "improved_sequence_count": int(
                np.sum(selected_scores < baseline_scores)
            ),
            "degraded_sequence_count": int(
                np.sum(selected_scores > baseline_scores)
            ),
            "relative_improvement_vs_submission_proxy": float(
                (selected_score - deployed_score) / deployed_score
            ),
            "projected_platform_score_if_ratio_is_unchanged": float(
                selected_score * transfer_ratio
            ),
            "first_place_score": args.first_place_score,
            "projection_warning": (
                "The projection is not a platform result and cannot prove first place."
            ),
        },
        "per_sequence": per_sequence,
        "phase_results": _phase_results(
            y_true,
            deployed_proxy,
            selected_prediction,
            altitude,
            groups,
        ),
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
    print(f"deployed_proxy={deployed_score:.15f}")
    print(f"selected_score={selected_score:.15f}")
    print(
        "projected_platform_if_ratio_unchanged="
        f"{selected_score * transfer_ratio:.15f}"
    )


if __name__ == "__main__":
    main()
