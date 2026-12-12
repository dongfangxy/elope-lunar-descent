"""Evaluate the selected raw-motion confidence gate on frozen OOF files."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.blend_motion_physics_confidence import (
    motion_confidence_gate,
    smooth_velocity_per_axis,
)
from scripts.blend_motion_physics_robust import fuse_sequence_arrays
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
    "scripts/evaluate_motion_confidence_gate.py",
    "scripts/blend_motion_physics_confidence.py",
    "scripts/blend_motion_physics_robust.py",
    "scripts/evaluate_postblend_smoothing.py",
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


def _load_oof(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        expected = {"y_true", "y_pred", "altitude", "groups"}
        if set(data.files) != expected:
            raise ValueError(
                f"OOF keys differ: expected={sorted(expected)}, "
                f"actual={sorted(data.files)}"
            )
        y_true = np.asarray(data["y_true"], dtype=np.float64)
        y_pred = np.asarray(data["y_pred"], dtype=np.float64)
        altitude = np.asarray(data["altitude"], dtype=np.float64)
        groups = np.asarray(data["groups"])
    return y_true, y_pred, altitude, groups


def _auxiliary_arrays(
    dataset_root: Path, groups: np.ndarray, motion_cache: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sequence_ids = np.unique(groups)
    motion = _load_motion(motion_cache, sequence_ids)
    physical_rows = []
    quality_rows = []
    for sequence_id in sequence_ids:
        seq = load_sequence(
            dataset_root / "train" / f"{int(sequence_id):04d}.npz"
        )
        counts = _event_counts(seq)
        physical_rows.append(_smooth_altitude_vz(seq, window=51))
        quality_rows.append(
            np.minimum(1.0, np.log1p(counts) / np.log1p(3000.0))
        )
    return motion, np.concatenate(physical_rows), np.concatenate(quality_rows)


def _grouped_confidence(
    motion: np.ndarray,
    groups: np.ndarray,
    median_window: int,
    tau: float,
    minimum: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    robust = np.asarray(motion, dtype=np.float64).copy()
    dispersion = np.empty(motion.shape[0], dtype=np.float64)
    gate = np.empty(motion.shape[0], dtype=np.float64)
    for sequence_id in np.unique(groups):
        mask = groups == sequence_id
        robust[mask], dispersion[mask], gate[mask] = motion_confidence_gate(
            motion[mask], median_window, tau, minimum
        )
    return robust, dispersion, gate


def _grouped_axis_smooth(
    values: np.ndarray,
    groups: np.ndarray,
    horizontal_window: int,
    vertical_window: int,
) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    for sequence_id in np.unique(groups):
        mask = groups == sequence_id
        result[mask] = smooth_velocity_per_axis(
            values[mask], horizontal_window, vertical_window
        )
    return result


def _fuse(
    model_s43: np.ndarray,
    motion: np.ndarray,
    physical_vz: np.ndarray,
    horizontal_weight: np.ndarray,
) -> np.ndarray:
    return fuse_sequence_arrays(
        model_s43, motion, physical_vz, horizontal_weight, weight_vz=0.5
    )


def _score_summary(
    y_true: np.ndarray,
    prediction: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    domain_weights: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    sequence_ids = np.unique(groups)
    scores = _sequence_scores(
        y_true, prediction, altitude, groups, sequence_ids
    )
    point_index = np.concatenate(
        [np.arange(int(np.sum(groups == sequence_id))) for sequence_id in sequence_ids]
    )
    tail = point_index >= 90
    return scores, {
        "equal_sequence_score": float(scores.mean()),
        "domain_weighted_score": float(
            np.average(scores, weights=domain_weights)
        ),
        "worst_four_sequence_mean": float(np.mean(np.sort(scores)[-4:])),
        "last_30_point_score": float(
            normalized_velocity_score(
                y_true[tail], prediction[tail], altitude[tail], groups[tail]
            )
        ),
    }


def evaluate_oof(
    model_oof: Path,
    dataset_root: Path,
    motion_cache: Path,
    median_window: int,
    tau: float,
    minimum: float,
    weight_high: float,
    horizontal_window: int,
    vertical_window: int,
    random_state: int,
) -> dict:
    y_true, raw_model, altitude, groups = _load_oof(model_oof)
    sequence_ids = np.unique(groups)
    motion, physical_vz, quality = _auxiliary_arrays(
        dataset_root, groups, motion_cache
    )
    domain_weights, domain_details = _domain_weights(
        dataset_root / "train", dataset_root / "test", sequence_ids
    )
    model_s43 = smooth_velocity_sequences(raw_model, groups, window=43)
    robust_motion, dispersion, gate = _grouped_confidence(
        motion, groups, median_window, tau, minimum
    )

    previous = _fuse(
        model_s43, robust_motion, physical_vz, 0.85 * quality
    )
    previous = smooth_velocity_sequences(previous, groups, window=31)
    selected = _fuse(
        model_s43, robust_motion, physical_vz, weight_high * quality * gate
    )
    selected = _grouped_axis_smooth(
        selected, groups, horizontal_window, vertical_window
    )

    previous_scores, previous_summary = _score_summary(
        y_true, previous, altitude, groups, domain_weights
    )
    selected_scores, selected_summary = _score_summary(
        y_true, selected, altitude, groups, domain_weights
    )
    differences = selected_scores - previous_scores
    rng = np.random.default_rng(random_state)
    samples = rng.choice(
        differences, size=(10000, differences.size), replace=True
    ).mean(axis=1)

    per_sequence = []
    for sequence_id, before, after in zip(
        sequence_ids, previous_scores, selected_scores, strict=True
    ):
        mask = groups == sequence_id
        per_sequence.append(
            {
                "sequence_id": int(sequence_id),
                "before_score": float(before),
                "after_score": float(after),
                "delta": float(after - before),
                "gate_mean": float(gate[mask].mean()),
                "dispersion_mean": float(dispersion[mask].mean()),
            }
        )

    return {
        "model_oof": str(model_oof),
        "model_oof_sha256": _sha256(model_oof),
        "previous_candidate_proxy": previous_summary,
        "selected_candidate_proxy": selected_summary,
        "selected_minus_previous": {
            key: float(selected_summary[key] - previous_summary[key])
            for key in previous_summary
        },
        "sequence_comparison": {
            "improved": int(np.sum(differences < 0.0)),
            "degraded": int(np.sum(differences > 0.0)),
            "unchanged": int(np.sum(differences == 0.0)),
        },
        "bootstrap_fixed_selected_candidate": {
            "random_state": random_state,
            "replicates": 10000,
            "mean_delta": float(differences.mean()),
            "p2_5": float(np.quantile(samples, 0.025)),
            "p50": float(np.quantile(samples, 0.50)),
            "p97_5": float(np.quantile(samples, 0.975)),
            "probability_improved": float(np.mean(samples < 0.0)),
            "scope_warning": (
                "The candidate was selected from a 4188-variant screen; this "
                "bootstrap is conditional on the selected parameters and does "
                "not remove model-selection optimism."
            ),
        },
        "confidence_gate": {
            "mean": float(gate.mean()),
            "p10": float(np.quantile(gate, 0.10)),
            "p50": float(np.quantile(gate, 0.50)),
            "p90": float(np.quantile(gate, 0.90)),
            "min": float(gate.min()),
            "max": float(gate.max()),
            "fraction_below_0p9": float(np.mean(gate < 0.9)),
        },
        "domain_weighting": domain_details,
        "per_sequence": per_sequence,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument(
        "--model-oof",
        type=Path,
        default=Path("outputs/analysis/cv_window05_f241_20260812.npz"),
    )
    parser.add_argument(
        "--alternative-model-oof",
        type=Path,
        default=Path(
            "outputs/analysis/cv_window05_f241_motionwin02_20260813.npz"
        ),
    )
    parser.add_argument(
        "--motion-cache",
        type=Path,
        default=Path("outputs/analysis/motion_field_win0.2_f241_20260812.npz"),
    )
    parser.add_argument("--motion-median-window", type=int, default=17)
    parser.add_argument("--confidence-tau", type=float, default=20.0)
    parser.add_argument("--confidence-minimum", type=float, default=0.25)
    parser.add_argument("--weight-h-high", type=float, default=0.95)
    parser.add_argument("--horizontal-smooth-window", type=int, default=31)
    parser.add_argument("--vertical-smooth-window", type=int, default=37)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(
            "outputs/analysis/motion_confidence_gate_validation_20260813.json"
        ),
    )
    args = parser.parse_args()

    parameters = {
        "motion_median_window": args.motion_median_window,
        "confidence_tau": args.confidence_tau,
        "confidence_minimum": args.confidence_minimum,
        "weight_h_high": args.weight_h_high,
        "quality_log_floor": 3000.0,
        "physical_vz_weight": 0.5,
        "horizontal_smooth_window": args.horizontal_smooth_window,
        "vertical_smooth_window": args.vertical_smooth_window,
        "random_state": args.random_state,
    }
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric_name": "normalized_velocity_error",
        "evidence_boundary": (
            "Local OOF evidence only; values are not platform scores."
        ),
        "selection_context": {
            "screened_variant_count": 4188,
            "mechanism": (
                "Reduce raw optical-flow contribution where rolling horizontal "
                "MAD is high; use only prediction-time visible signals."
            ),
        },
        "parameters": parameters,
        "primary_model": evaluate_oof(
            args.model_oof,
            args.dataset_root,
            args.motion_cache,
            args.motion_median_window,
            args.confidence_tau,
            args.confidence_minimum,
            args.weight_h_high,
            args.horizontal_smooth_window,
            args.vertical_smooth_window,
            args.random_state,
        ),
        "alternative_motion_feature_window_0p2_model": evaluate_oof(
            args.alternative_model_oof,
            args.dataset_root,
            args.motion_cache,
            args.motion_median_window,
            args.confidence_tau,
            args.confidence_minimum,
            args.weight_h_high,
            args.horizontal_smooth_window,
            args.vertical_smooth_window,
            args.random_state,
        ),
        "runtime": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "numpy": np.__version__,
        },
        "source_sha256": _source_sha256(),
    }
    primary = result["primary_model"]["selected_candidate_proxy"]
    alternative = result[
        "alternative_motion_feature_window_0p2_model"
    ]["selected_candidate_proxy"]
    result["model_choice"] = {
        "selected": "primary_model",
        "reason": (
            "The motion-feature-window-0.2 model is better before fusion but "
            "slightly worse after the fixed confidence-gated production chain."
        ),
        "primary_equal_sequence_score": primary["equal_sequence_score"],
        "alternative_equal_sequence_score": alternative["equal_sequence_score"],
        "alternative_minus_primary": float(
            alternative["equal_sequence_score"]
            - primary["equal_sequence_score"]
        ),
    }
    result["input_sha256"] = {
        "motion_cache": _sha256(args.motion_cache),
        "model_oof": _sha256(args.model_oof),
        "alternative_model_oof": _sha256(args.alternative_model_oof),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved={args.output_json}")
    print(
        "primary_selected="
        f"{primary['equal_sequence_score']:.15f}"
    )
    print(
        "alternative_selected="
        f"{alternative['equal_sequence_score']:.15f}"
    )


if __name__ == "__main__":
    main()
