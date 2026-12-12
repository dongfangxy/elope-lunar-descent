from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import lightgbm
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import list_npz_files, load_sequence
from src.features.window_features import (
    build_adaptive_spectral_confidence_features_for_sequence,
    build_adaptive_spectral_features_for_sequence,
    build_enhanced_features_for_sequence,
    build_features_for_sequence,
    build_labels_for_sequence,
    build_motion_timesurface_features_for_sequence,
    build_timesurface_features_for_sequence,
)
from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig
from src.models.smoothing import smooth_velocity_sequences
from src.validation.submission import expected_submission_lengths, validate_submission

FEATURE_BUILDERS = {
    "adaptive_spectral_confidence": build_adaptive_spectral_confidence_features_for_sequence,
    "adaptive_spectral_cmax": build_adaptive_spectral_features_for_sequence,
    "baseline": build_features_for_sequence,
    "enhanced": build_enhanced_features_for_sequence,
    "timesurface": build_timesurface_features_for_sequence,
    "motion_timesurface": build_motion_timesurface_features_for_sequence,
}

SOURCE_FILES = (
    "scripts/infer_and_export.py",
    "src/data/io.py",
    "src/features/window_features.py",
    "src/models/baseline_regressor.py",
    "src/models/contrast_maximization.py",
    "src/models/motion_field.py",
    "src/models/smoothing.py",
    "src/validation/submission.py",
)


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def _assemble_train(
    train_dir: Path,
    window_sec: float,
    features: str,
    flow_grid_size: int,
    flow_tau: float,
    motion_cap: float,
    motion_focal: float,
    weight_exponent: float,
    cmax_config: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_files = list_npz_files(train_dir)
    if not train_files:
        raise FileNotFoundError(f"No training NPZ files found in {train_dir}")

    feature_builder = FEATURE_BUILDERS[features]
    x_list = []
    y_list = []
    altitude_list = []
    for fp in train_files:
        seq = load_sequence(fp)
        if features in {"adaptive_spectral_cmax", "adaptive_spectral_confidence"}:
            x_list.append(
                feature_builder(
                    seq,
                    window_sec=window_sec,
                    tau=flow_tau,
                    motion_cap=motion_cap,
                    **cmax_config,
                )
            )
        elif features == "motion_timesurface":
            x_list.append(
                feature_builder(
                    seq,
                    window_sec=window_sec,
                    tau=flow_tau,
                    motion_cap=motion_cap,
                    motion_f=motion_focal,
                )
            )
        elif features == "timesurface":
            x_list.append(
                feature_builder(seq, window_sec=window_sec, tau=flow_tau)
            )
        elif features == "enhanced":
            x_list.append(
                feature_builder(seq, window_sec=window_sec, grid_size=flow_grid_size)
            )
        else:
            x_list.append(feature_builder(seq, window_sec=window_sec))
        y_list.append(build_labels_for_sequence(seq))
        altitude_list.append(np.asarray(seq.traj[:, 2], dtype=np.float64))
    x_all = np.vstack(x_list)
    y_all = np.vstack(y_list)
    altitude_all = np.concatenate(altitude_list)
    if not np.all(np.isfinite(x_all)):
        raise ValueError("training features contain non-finite values")
    if not np.all(np.isfinite(y_all)):
        raise ValueError("training labels contain non-finite values")
    sample_weight = (
        np.abs(altitude_all) ** (-weight_exponent)
        if weight_exponent > 0.0
        else None
    )
    return x_all, y_all, sample_weight


def _infer_test(
    test_dir: Path,
    model: BaselineRegressor,
    window_sec: float,
    features: str,
    flow_grid_size: int,
    flow_tau: float,
    motion_cap: float,
    motion_focal: float,
    cmax_config: dict,
    smooth_window: int = 0,
) -> dict:
    test_files = list_npz_files(test_dir)
    if not test_files:
        raise FileNotFoundError(f"No test NPZ files found in {test_dir}")

    feature_builder = FEATURE_BUILDERS[features]
    result: dict[str, dict[str, list[float]]] = {}
    for fp in test_files:
        seq = load_sequence(fp)
        if features in {"adaptive_spectral_cmax", "adaptive_spectral_confidence"}:
            x = feature_builder(
                seq,
                window_sec=window_sec,
                tau=flow_tau,
                motion_cap=motion_cap,
                **cmax_config,
            )
        elif features == "motion_timesurface":
            x = feature_builder(
                seq,
                window_sec=window_sec,
                tau=flow_tau,
                motion_cap=motion_cap,
                motion_f=motion_focal,
            )
        elif features == "timesurface":
            x = feature_builder(seq, window_sec=window_sec, tau=flow_tau)
        elif features == "enhanced":
            x = feature_builder(seq, window_sec=window_sec, grid_size=flow_grid_size)
        else:
            x = feature_builder(seq, window_sec=window_sec)
        if not np.all(np.isfinite(x)):
            raise ValueError(
                f"test features contain non-finite values for sequence {seq.sequence_id}"
            )
        pred = model.predict(x)
        if smooth_window > 0:
            groups = np.zeros(pred.shape[0], dtype=np.int64)
            pred = smooth_velocity_sequences(pred, groups, smooth_window)
        result[str(int(seq.sequence_id))] = {
            "vx": pred[:, 0].astype(float).tolist(),
            "vy": pred[:, 1].astype(float).tolist(),
            "vz": pred[:, 2].astype(float).tolist(),
        }
    return result


def dump_prediction_plots(
    submission: dict,
    dataset_root: Path,
    plot_dir: Path,
    n_seq_plot: int = 6,
) -> None:
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    test_dir = dataset_root / "test"
    seq_paths = list_npz_files(test_dir)
    seq_ids = [str(int(p.stem)) for p in seq_paths]
    vx_all = np.concatenate(
        [np.asarray(submission[s]["vx"], dtype=np.float64) for s in seq_ids]
    )
    vy_all = np.concatenate(
        [np.asarray(submission[s]["vy"], dtype=np.float64) for s in seq_ids]
    )
    vz_all = np.concatenate(
        [np.asarray(submission[s]["vz"], dtype=np.float64) for s in seq_ids]
    )

    fig = plt.figure(figsize=(12, 4))
    for i, (arr, name) in enumerate(
        ((vx_all, "vx"), (vy_all, "vy"), (vz_all, "vz"))
    ):
        ax = fig.add_subplot(1, 3, i + 1)
        ax.hist(arr, bins=40)
        ax.set_title(f"test {name} distribution")
        ax.set_xlabel("value")
        ax.set_ylabel("freq")
    fig.tight_layout()
    fig.savefig(plot_dir / "test_velocity_distribution.png", dpi=150)
    plt.close(fig)

    pick = seq_ids[: min(n_seq_plot, len(seq_ids))]
    fig = plt.figure(figsize=(12, 2 * len(pick)))
    for row_index, sequence_id in enumerate(pick):
        seq = load_sequence(test_dir / f"{int(sequence_id):04d}.npz")
        ax = fig.add_subplot(len(pick), 1, row_index + 1)
        ax.plot(seq.timestamps_sec, submission[sequence_id]["vx"], label="vx")
        ax.plot(seq.timestamps_sec, submission[sequence_id]["vy"], label="vy")
        ax.plot(seq.timestamps_sec, submission[sequence_id]["vz"], label="vz")
        ax.set_title(f"test seq {sequence_id} velocity curves")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("velocity")
        if row_index == 0:
            ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(plot_dir / "test_sample_velocity_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--window-sec", type=float, default=0.2)
    parser.add_argument(
        "--features", type=str, choices=tuple(FEATURE_BUILDERS), default="baseline"
    )
    parser.add_argument("--flow-grid-size", type=int, default=8)
    parser.add_argument("--flow-tau", type=float, default=0.05)
    parser.add_argument("--motion-cap", type=float, default=200.0)
    parser.add_argument("--motion-focal", type=float, default=241.4,
                        help="camera focal length px (paper: dataset generated with 1.207 -> 241.4)")
    parser.add_argument("--cmax-min-half-window", type=float, default=0.1)
    parser.add_argument("--cmax-max-half-window", type=float, default=0.5)
    parser.add_argument("--cmax-min-events", type=int, default=7000)
    parser.add_argument("--cmax-max-events", type=int, default=12000)
    parser.add_argument("--cmax-cutoff-sigma", type=float, default=30.0)
    parser.add_argument("--cmax-step-xy", type=float, default=20.0)
    parser.add_argument("--cmax-step-z", type=float, default=15.0)
    parser.add_argument("--cmax-search-passes", type=int, default=1)
    parser.add_argument("--weight-exp", type=float, default=0.0)
    parser.add_argument("--smooth-window", type=int, default=0)
    parser.add_argument(
        "--model-type",
        choices=("random_forest", "hist_gradient_boosting", "lightgbm"),
        default="random_forest",
    )
    parser.add_argument("--output-json", type=Path, default=Path("outputs/submission_baseline.json"))
    parser.add_argument("--metadata-json", type=Path)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=20)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--hgb-max-iter", type=int, default=300)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=31)
    parser.add_argument("--hgb-min-samples-leaf", type=int, default=10)
    parser.add_argument("--hgb-l2-regularization", type=float, default=1.0)
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.03)
    parser.add_argument("--lgbm-num-leaves", type=int, default=15)
    parser.add_argument("--lgbm-min-child-samples", type=int, default=20)
    parser.add_argument("--lgbm-reg-alpha", type=float, default=0.0)
    parser.add_argument("--lgbm-reg-lambda", type=float, default=1.0)
    parser.add_argument("--plot-dir", type=Path, default=Path("outputs/infer_plots"))
    parser.add_argument("--plot-seq-count", type=int, default=6)
    args = parser.parse_args()

    train_dir = args.dataset_root / "train"
    test_dir = args.dataset_root / "test"
    cmax_config = {
        "cmax_min_half_window": args.cmax_min_half_window,
        "cmax_max_half_window": args.cmax_max_half_window,
        "cmax_min_events": args.cmax_min_events,
        "cmax_max_events": args.cmax_max_events,
        "cmax_cutoff_sigma": args.cmax_cutoff_sigma,
        "cmax_step_xy": args.cmax_step_xy,
        "cmax_step_z": args.cmax_step_z,
        "cmax_search_passes": args.cmax_search_passes,
    }
    x_train, y_train, sample_weight = _assemble_train(
        train_dir,
        window_sec=args.window_sec,
        features=args.features,
        flow_grid_size=args.flow_grid_size,
        flow_tau=args.flow_tau,
        motion_cap=args.motion_cap,
        motion_focal=args.motion_focal,
        weight_exponent=args.weight_exp,
        cmax_config=cmax_config,
    )

    cfg = BaselineRegressorConfig(
        model_type=args.model_type,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        hgb_max_iter=args.hgb_max_iter,
        hgb_learning_rate=args.hgb_learning_rate,
        hgb_max_leaf_nodes=args.hgb_max_leaf_nodes,
        hgb_min_samples_leaf=args.hgb_min_samples_leaf,
        hgb_l2_regularization=args.hgb_l2_regularization,
        lgbm_learning_rate=args.lgbm_learning_rate,
        lgbm_num_leaves=args.lgbm_num_leaves,
        lgbm_min_child_samples=args.lgbm_min_child_samples,
        lgbm_reg_alpha=args.lgbm_reg_alpha,
        lgbm_reg_lambda=args.lgbm_reg_lambda,
    )
    model = BaselineRegressor(cfg).fit(x_train, y_train, sample_weight=sample_weight)
    submission = _infer_test(
        test_dir,
        model,
        window_sec=args.window_sec,
        features=args.features,
        flow_grid_size=args.flow_grid_size,
        flow_tau=args.flow_tau,
        motion_cap=args.motion_cap,
        motion_focal=args.motion_focal,
        cmax_config=cmax_config,
        smooth_window=args.smooth_window,
    )
    expected_lengths = expected_submission_lengths(test_dir)
    validated_lengths = validate_submission(submission, expected_lengths)

    plots_written = True
    try:
        dump_prediction_plots(
            submission=submission,
            dataset_root=args.dataset_root,
            plot_dir=args.plot_dir,
            n_seq_plot=args.plot_seq_count,
        )
    except Exception as exc:
        plots_written = False
        print(f"warning: failed to create inference plots: {exc}", file=sys.stderr)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(submission, ensure_ascii=False), encoding="utf-8"
    )

    metadata_path = args.metadata_json or args.output_json.with_suffix(".meta.json")
    metadata = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission_file": str(args.output_json),
        "dataset_root": str(args.dataset_root),
        "window_sec": args.window_sec,
        "features": args.features,
        "flow_grid_size": args.flow_grid_size,
        "flow_tau": args.flow_tau,
        "motion_cap": args.motion_cap,
        "cmax": cmax_config,
        "weight_exponent": args.weight_exp,
        "smooth_window": args.smooth_window,
        "model_type": args.model_type,
        "model": asdict(cfg),
        "runtime": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "source_sha256": _source_sha256(),
        "validation": {
            "sequence_count": len(validated_lengths),
            "timestamp_count": int(sum(validated_lengths.values())),
            "sequence_lengths": validated_lengths,
        },
        "plots_written": plots_written,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"saved={args.output_json}")
    print(f"metadata={metadata_path}")
    print(f"plots_written={plots_written}")


if __name__ == "__main__":
    main()
