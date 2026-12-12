"""Evaluate distance-gated trajectory-neighbor residual transfer."""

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
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.blend_knn_residual_transfer import (
    distance_gate,
    final_training_chain,
    model_config,
    standardized_distances,
    visible_sequence_descriptor,
)
from scripts.evaluate_motion_confidence_gate import _auxiliary_arrays
from scripts.evaluate_postblend_smoothing import _domain_weights
from src.data.io import load_sequence
from src.models.baseline_regressor import BaselineRegressor
from src.validation.cv import _altitude_weights
from src.validation.metrics import normalized_velocity_score


SOURCE_FILES = (
    "scripts/evaluate_knn_residual_transfer.py",
    "scripts/blend_knn_residual_transfer.py",
    "scripts/blend_motion_physics_confidence.py",
    "scripts/evaluate_motion_confidence_gate.py",
    "scripts/evaluate_postblend_smoothing.py",
    "src/data/io.py",
    "src/models/baseline_regressor.py",
    "src/models/smoothing.py",
    "src/validation/cv.py",
    "src/validation/metrics.py",
)

FIXED_CANDIDATE = {
    "template": "smooth61",
    "k": 1,
    "weighting": "uniform",
    "scale": 0.75,
    "distance_start": 0.75,
    "distance_width": 0.5,
    "distance_floor": 0.0,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {relative: _sha256(ROOT / relative) for relative in SOURCE_FILES}


def _candidate_grid() -> list[dict]:
    gates = [
        {
            "distance_start": 0.0,
            "distance_width": 1.0,
            "distance_floor": 1.0,
        }
    ]
    gates.extend(
        {
            "distance_start": start,
            "distance_width": width,
            "distance_floor": floor,
        }
        for start in (0.75, 1.0, 1.25)
        for width in (0.5, 1.0)
        for floor in (0.0, 0.25)
    )
    return [
        {
            "template": template,
            "k": k,
            "weighting": weighting,
            "scale": scale,
            **gate,
        }
        for template in ("linear", "smooth31", "smooth61")
        for k in (1, 3, 5)
        for weighting in ("uniform", "inverse")
        for scale in (0.25, 0.50, 0.75)
        for gate in gates
    ]


def _candidate_name(candidate: dict) -> str:
    base = (
        f"{candidate['template']}_k{candidate['k']}_"
        f"{candidate['weighting']}_s{candidate['scale']:.2f}"
    )
    if candidate["distance_floor"] == 1.0:
        return f"{base}_gate_none"
    return (
        f"{base}_d{candidate['distance_start']:.2f}_"
        f"w{candidate['distance_width']:.2f}_"
        f"f{candidate['distance_floor']:.2f}"
    )


def _fit_context(
    x: np.ndarray,
    y: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    motion: np.ndarray,
    physical_vz: np.ndarray,
    event_quality: np.ndarray,
    train_sequence_indices: np.ndarray,
    target_sequence_indices: np.ndarray,
    sequence_ids: np.ndarray,
) -> dict:
    train_ids = sequence_ids[train_sequence_indices]
    target_ids = sequence_ids[target_sequence_indices]
    train_mask = np.isin(groups, train_ids)
    target_mask = np.isin(groups, target_ids)
    model = BaselineRegressor(model_config())
    weights = _altitude_weights(altitude[train_mask], weight_exponent=2.0)
    model.fit(x[train_mask], y[train_mask], sample_weight=weights)
    train_raw = model.predict(x[train_mask])
    target_raw = model.predict(x[target_mask])
    train_prediction = final_training_chain(
        train_raw,
        groups[train_mask],
        motion[train_mask],
        physical_vz[train_mask],
        event_quality[train_mask],
    )
    target_prediction = final_training_chain(
        target_raw,
        groups[target_mask],
        motion[target_mask],
        physical_vz[target_mask],
        event_quality[target_mask],
    )
    return {
        "train_indices": train_sequence_indices,
        "target_indices": target_sequence_indices,
        "train_residual": np.stack(
            [
                y[groups == value]
                - train_prediction[groups[train_mask] == value]
                for value in train_ids
            ]
        ),
        "target_baseline": np.stack(
            [target_prediction[groups[target_mask] == value] for value in target_ids]
        ),
        "target_truth": np.stack([y[groups == value] for value in target_ids]),
        "target_altitude": np.stack(
            [altitude[groups == value] for value in target_ids]
        ),
        "target_mask": target_mask,
        "target_raw": target_raw,
    }


def _residual_templates(residual: np.ndarray) -> dict[str, np.ndarray]:
    t = np.linspace(-1.0, 1.0, residual.shape[1])
    design = np.column_stack([np.ones_like(t), t])
    linear = np.empty_like(residual)
    for index in range(residual.shape[0]):
        coefficients = np.linalg.lstsq(design, residual[index], rcond=None)[0]
        linear[index] = design @ coefficients
    return {
        "linear": linear,
        "smooth31": savgol_filter(residual, 31, 2, axis=1, mode="interp"),
        "smooth61": savgol_filter(residual, 61, 2, axis=1, mode="interp"),
    }


def _prepare_context(context: dict, descriptors: np.ndarray) -> dict:
    prepared = {**context, "templates": _residual_templates(context["train_residual"])}
    neighbor_rows = []
    train_descriptors = descriptors[context["train_indices"]]
    for target_index in context["target_indices"]:
        distances = standardized_distances(
            train_descriptors, descriptors[int(target_index)]
        )
        order = np.argsort(distances, kind="stable")[:5]
        neighbor_rows.append(
            {
                "local_order": order,
                "global_order": context["train_indices"][order],
                "distances": distances[order],
            }
        )
    prepared["neighbors"] = neighbor_rows
    return prepared


def _evaluate_context(
    context: dict, candidate: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    prediction = context["target_baseline"].copy()
    details = []
    for output_index, neighbor in enumerate(context["neighbors"]):
        count = min(int(candidate["k"]), neighbor["local_order"].size)
        local_order = neighbor["local_order"][:count]
        selected_distances = neighbor["distances"][:count]
        selected_global = neighbor["global_order"][:count]
        if candidate["weighting"] == "uniform":
            weights = np.ones(count, dtype=np.float64)
        else:
            weights = 1.0 / np.maximum(selected_distances, 0.1)
        weights /= weights.sum()
        correction = np.tensordot(
            weights,
            context["templates"][candidate["template"]][local_order],
            axes=(0, 0),
        )
        gate = distance_gate(
            float(selected_distances.mean()),
            start=float(candidate["distance_start"]),
            width=float(candidate["distance_width"]),
            floor=float(candidate["distance_floor"]),
        )
        effective_scale = float(candidate["scale"]) * gate
        prediction[output_index, :, :2] += effective_scale * correction[:, :2]
        details.append(
            {
                "target_index": int(context["target_indices"][output_index]),
                "neighbors": selected_global.tolist(),
                "distances": selected_distances.tolist(),
                "distance_gate": gate,
                "effective_scale": effective_scale,
            }
        )

    sequence_scores = []
    tail_scores = []
    group = np.zeros(prediction.shape[1], dtype=np.int64)
    tail = np.arange(prediction.shape[1]) >= 90
    for index in range(prediction.shape[0]):
        sequence_scores.append(
            normalized_velocity_score(
                context["target_truth"][index],
                prediction[index],
                context["target_altitude"][index],
                group,
            )
        )
        tail_scores.append(
            normalized_velocity_score(
                context["target_truth"][index, tail],
                prediction[index, tail],
                context["target_altitude"][index, tail],
                group[tail],
            )
        )
    return prediction, np.asarray(sequence_scores), np.asarray(tail_scores), details


def _baseline_candidate() -> dict:
    return {
        "template": "linear",
        "k": 1,
        "weighting": "uniform",
        "scale": 0.0,
        "distance_start": 0.0,
        "distance_width": 1.0,
        "distance_floor": 1.0,
    }


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _summary(
    baseline: np.ndarray,
    corrected: np.ndarray,
    baseline_tail: np.ndarray,
    corrected_tail: np.ndarray,
    domain_weights: np.ndarray,
) -> dict:
    difference = corrected - baseline
    rng = np.random.default_rng(42)
    samples = rng.choice(
        difference, size=(10000, difference.size), replace=True
    ).mean(axis=1)
    return {
        "baseline_score": float(baseline.mean()),
        "corrected_score": float(corrected.mean()),
        "delta": float(difference.mean()),
        "relative_improvement": float(-difference.mean() / baseline.mean()),
        "domain_baseline": float(np.average(baseline, weights=domain_weights)),
        "domain_corrected": float(np.average(corrected, weights=domain_weights)),
        "worst4_baseline": float(np.mean(np.sort(baseline)[-4:])),
        "worst4_corrected": float(np.mean(np.sort(corrected)[-4:])),
        "tail_baseline": float(baseline_tail.mean()),
        "tail_corrected": float(corrected_tail.mean()),
        "improved_sequences": int(np.sum(difference < 0.0)),
        "degraded_sequences": int(np.sum(difference > 0.0)),
        "median_delta": float(np.median(difference)),
        "bootstrap": {
            "p2_5": float(np.quantile(samples, 0.025)),
            "p50": float(np.quantile(samples, 0.50)),
            "p97_5": float(np.quantile(samples, 0.975)),
            "probability_improved": float(np.mean(samples < 0.0)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=Path("outputs/runs/event_encoder_pretrain/frames_cache_f241.npz"),
    )
    parser.add_argument(
        "--reference-oof",
        type=Path,
        default=Path("outputs/analysis/cv_window05_f241_20260812.npz"),
    )
    parser.add_argument(
        "--motion-cache",
        type=Path,
        default=Path("outputs/analysis/motion_field_win0.2_f241_20260812.npz"),
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    args = parser.parse_args()

    started = perf_counter()
    with np.load(args.feature_cache, allow_pickle=False) as data:
        x = np.asarray(data["x"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64)
        altitude = np.asarray(data["altitude"], dtype=np.float64)
        groups = np.asarray(data["groups"])
    with np.load(args.reference_oof, allow_pickle=False) as data:
        reference_raw = np.asarray(data["y_pred"], dtype=np.float64)
    sequence_ids = np.unique(groups)
    motion, physical_vz, event_quality = _auxiliary_arrays(
        args.dataset_root, groups, args.motion_cache
    )
    descriptors = np.vstack(
        [
            visible_sequence_descriptor(
                load_sequence(
                    args.dataset_root / "train" / f"{int(sequence_id):04d}.npz"
                )
            )
            for sequence_id in sequence_ids
        ]
    )
    domain_weights, domain_details = _domain_weights(
        args.dataset_root / "train", args.dataset_root / "test", sequence_ids
    )
    grid = _candidate_grid()
    outer_splits = list(GroupKFold(n_splits=5).split(x, y, groups))
    reconstructed_raw = np.empty_like(reference_raw)
    arrays = {
        "baseline_score": np.empty(len(sequence_ids)),
        "fixed_score": np.empty(len(sequence_ids)),
        "nested_score": np.empty(len(sequence_ids)),
        "baseline_tail": np.empty(len(sequence_ids)),
        "fixed_tail": np.empty(len(sequence_ids)),
        "nested_tail": np.empty(len(sequence_ids)),
        "baseline_prediction": np.empty_like(y),
        "fixed_prediction": np.empty_like(y),
        "nested_prediction": np.empty_like(y),
    }
    fixed_details = []
    nested_choices = []

    for outer_fold, (outer_train_rows, outer_valid_rows) in enumerate(
        outer_splits, start=1
    ):
        outer_train_ids = np.unique(groups[outer_train_rows])
        outer_valid_ids = np.unique(groups[outer_valid_rows])
        outer_train_indices = np.asarray(
            [np.flatnonzero(sequence_ids == value)[0] for value in outer_train_ids]
        )
        outer_valid_indices = np.asarray(
            [np.flatnonzero(sequence_ids == value)[0] for value in outer_valid_ids]
        )
        inner_contexts = []
        inner_groups = groups[outer_train_rows]
        for inner_train_local, inner_valid_local in GroupKFold(n_splits=5).split(
            x[outer_train_rows], y[outer_train_rows], inner_groups
        ):
            inner_train_ids = np.unique(inner_groups[inner_train_local])
            inner_valid_ids = np.unique(inner_groups[inner_valid_local])
            inner_train_indices = np.asarray(
                [np.flatnonzero(sequence_ids == value)[0] for value in inner_train_ids]
            )
            inner_valid_indices = np.asarray(
                [np.flatnonzero(sequence_ids == value)[0] for value in inner_valid_ids]
            )
            inner_contexts.append(
                _prepare_context(
                    _fit_context(
                        x,
                        y,
                        altitude,
                        groups,
                        motion,
                        physical_vz,
                        event_quality,
                        inner_train_indices,
                        inner_valid_indices,
                        sequence_ids,
                    ),
                    descriptors,
                )
            )
        inner_means = []
        for candidate in grid:
            scores = []
            for context in inner_contexts:
                scores.extend(_evaluate_context(context, candidate)[1].tolist())
            inner_means.append(float(np.mean(scores)))
        selected_index = int(np.argmin(inner_means))
        selected = grid[selected_index]

        context = _prepare_context(
            _fit_context(
                x,
                y,
                altitude,
                groups,
                motion,
                physical_vz,
                event_quality,
                outer_train_indices,
                outer_valid_indices,
                sequence_ids,
            ),
            descriptors,
        )
        reconstructed_raw[context["target_mask"]] = context["target_raw"]
        baseline_prediction, baseline_scores, baseline_tail, _ = _evaluate_context(
            context, _baseline_candidate()
        )
        fixed_prediction, fixed_scores, fixed_tail, fixed_neighbors = _evaluate_context(
            context, FIXED_CANDIDATE
        )
        nested_prediction, nested_scores, nested_tail, nested_neighbors = (
            _evaluate_context(context, selected)
        )
        for key, values in (
            ("baseline_score", baseline_scores),
            ("fixed_score", fixed_scores),
            ("nested_score", nested_scores),
            ("baseline_tail", baseline_tail),
            ("fixed_tail", fixed_tail),
            ("nested_tail", nested_tail),
        ):
            arrays[key][outer_valid_indices] = values
        for key, values in (
            ("baseline_prediction", baseline_prediction),
            ("fixed_prediction", fixed_prediction),
            ("nested_prediction", nested_prediction),
        ):
            for local_index, sequence_id in enumerate(outer_valid_ids):
                arrays[key][groups == sequence_id] = values[local_index]
        fixed_details.extend(fixed_neighbors)
        nested_choices.append(
            {
                "fold": outer_fold,
                "selected": _candidate_name(selected),
                "inner_score": inner_means[selected_index],
                "valid_sequence_ids": outer_valid_ids.tolist(),
                "baseline_mean": float(baseline_scores.mean()),
                "corrected_mean": float(nested_scores.mean()),
                "neighbors": nested_neighbors,
            }
        )
        print(json.dumps(nested_choices[-1], ensure_ascii=False), flush=True)

    raw_difference = float(np.max(np.abs(reconstructed_raw - reference_raw)))
    if raw_difference != 0.0:
        raise RuntimeError(f"raw OOF parity failed: max_abs_difference={raw_difference}")

    train_loo_distances = []
    for held_index in range(len(sequence_ids)):
        library_mask = np.arange(len(sequence_ids)) != held_index
        train_loo_distances.append(
            float(
                np.min(
                    standardized_distances(
                        descriptors[library_mask], descriptors[held_index]
                    )
                )
            )
        )
    test_distances = []
    test_gates = []
    for path in sorted((args.dataset_root / "test").glob("*.npz")):
        descriptor = visible_sequence_descriptor(load_sequence(path))
        nearest = float(np.min(standardized_distances(descriptors, descriptor)))
        test_distances.append(nearest)
        test_gates.append(
            distance_gate(
                nearest,
                start=FIXED_CANDIDATE["distance_start"],
                width=FIXED_CANDIDATE["distance_width"],
                floor=FIXED_CANDIDATE["distance_floor"],
            )
        )

    fixed_summary = _summary(
        arrays["baseline_score"],
        arrays["fixed_score"],
        arrays["baseline_tail"],
        arrays["fixed_tail"],
        domain_weights,
    )
    nested_summary = _summary(
        arrays["baseline_score"],
        arrays["nested_score"],
        arrays["baseline_tail"],
        arrays["nested_tail"],
        domain_weights,
    )
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric_name": "normalized_velocity_error",
        "evidence_boundary": (
            "Training grouped OOF only. Double-nested selection excludes every "
            "target sequence from model fitting, residual library, and selection."
        ),
        "current_platform_score": 0.0074118633914475466,
        "public_first_score": 0.0071449351581660174,
        "required_platform_relative_improvement": float(
            1.0 - 0.0071449351581660174 / 0.0074118633914475466
        ),
        "raw_oof_parity_max_abs_difference": raw_difference,
        "fixed_candidate": {"configuration": FIXED_CANDIDATE, **fixed_summary},
        "double_nested_selection": {
            "candidate_count": len(grid),
            **nested_summary,
            "choices": nested_choices,
        },
        "coverage_audit": {
            "train_leave_one_out_nearest_distance": _distribution(
                np.asarray(train_loo_distances)
            ),
            "test_nearest_distance": _distribution(np.asarray(test_distances)),
            "test_distance_gate": _distribution(np.asarray(test_gates)),
            "test_fraction_gate_below_0p25": float(
                np.mean(np.asarray(test_gates) < 0.25)
            ),
        },
        "fixed_candidate_neighbors": fixed_details,
        "domain_weighting": domain_details,
        "inputs": {
            "feature_cache": str(args.feature_cache),
            "feature_cache_sha256": _sha256(args.feature_cache),
            "reference_oof": str(args.reference_oof),
            "reference_oof_sha256": _sha256(args.reference_oof),
            "motion_cache": str(args.motion_cache),
            "motion_cache_sha256": _sha256(args.motion_cache),
        },
        "runtime": {
            "seconds": perf_counter() - started,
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
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        y_true=y,
        altitude=altitude,
        groups=groups,
        baseline_prediction=arrays["baseline_prediction"],
        fixed_prediction=arrays["fixed_prediction"],
        nested_prediction=arrays["nested_prediction"],
    )
    print(f"saved_json={args.output_json}")
    print(f"saved_npz={args.output_npz}")
    print(f"fixed={json.dumps(fixed_summary)}")
    print(f"nested={json.dumps(nested_summary)}")
    print(f"coverage={json.dumps(result['coverage_audit'])}")


if __name__ == "__main__":
    main()
