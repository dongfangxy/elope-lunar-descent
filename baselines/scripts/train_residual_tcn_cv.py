from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from sklearn.model_selection import GroupKFold

from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig
from src.models.sequence_lstm import (
    BoundedResidualTCN,
    predict_sequences,
    train_one_epoch,
)
from src.models.smoothing import smooth_velocity_sequences
from src.validation.metrics import normalized_velocity_score, velocity_vector_rmse


SOURCE_FILES = (
    "scripts/train_residual_tcn_cv.py",
    "src/models/baseline_regressor.py",
    "src/models/sequence_lstm.py",
    "src/models/smoothing.py",
    "src/validation/metrics.py",
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _fraction(value: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or not 0.0 < parsed < 0.5:
        raise argparse.ArgumentTypeError("value must be finite and in (0, 0.5)")
    return parsed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_sha256() -> dict[str, str]:
    return {relative_path: _sha256(ROOT / relative_path) for relative_path in SOURCE_FILES}


def _load_cache(
    path: Path,
    max_sequences: int | None,
    sequence_start: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as cache:
        required = {"x", "y", "altitude", "groups"}
        missing = sorted(required - set(cache.files))
        if missing:
            raise ValueError(f"feature cache missing arrays: {missing}")
        x = np.asarray(cache["x"], dtype=np.float64)
        y = np.asarray(cache["y"], dtype=np.float64)
        altitude = np.asarray(cache["altitude"], dtype=np.float64)
        groups = np.asarray(cache["groups"])
        metadata = (
            json.loads(str(np.asarray(cache["metadata_json"]).item()))
            if "metadata_json" in cache.files
            else {}
        )
    if x.ndim != 2 or y.shape != (x.shape[0], 3):
        raise ValueError(f"invalid cache shapes: x={x.shape}, y={y.shape}")
    if altitude.shape != (x.shape[0],) or groups.shape != (x.shape[0],):
        raise ValueError(
            f"invalid cache shapes: altitude={altitude.shape}, groups={groups.shape}"
        )
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("feature cache contains non-finite features or targets")
    if not np.all(np.isfinite(altitude)) or np.any(np.abs(altitude) <= 0.0):
        raise ValueError("feature cache altitude must be finite and non-zero")

    sequence_ids = np.unique(groups)
    if sequence_start < 0:
        raise ValueError("sequence_start must be non-negative")
    if sequence_start >= sequence_ids.size:
        raise ValueError("sequence_start exceeds available sequence count")
    sequence_ids = sequence_ids[sequence_start:]
    if max_sequences is not None:
        if max_sequences < 2:
            raise ValueError("max_sequences must be at least two")
        sequence_ids = sequence_ids[:max_sequences]
    selected = np.isin(groups, sequence_ids)
    x, y, altitude, groups = (
        x[selected],
        y[selected],
        altitude[selected],
        groups[selected],
    )
    return x, y, np.abs(altitude), groups, metadata


def split_train_early_groups(
    sequence_ids: np.ndarray,
    early_fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic, disjoint epoch-training and early-stop groups."""
    unique = np.unique(np.asarray(sequence_ids))
    if unique.size < 3:
        raise ValueError("at least three outer-training sequences are required")
    if not np.isfinite(early_fraction) or not 0.0 < early_fraction < 0.5:
        raise ValueError("early_fraction must be finite and in (0, 0.5)")
    early_count = int(math.ceil(unique.size * float(early_fraction)))
    early_count = min(max(early_count, 1), unique.size - 2)
    shuffled = unique.copy()
    np.random.default_rng(int(random_state)).shuffle(shuffled)
    early = np.sort(shuffled[:early_count])
    train = np.sort(shuffled[early_count:])
    return train, early


def _indices_for_groups(groups: np.ndarray, selected_groups: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isin(groups, selected_groups))


def _sequence_arrays(values: np.ndarray, groups: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    sequence_ids = np.unique(groups)
    sequences = [np.asarray(values[groups == group]) for group in sequence_ids]
    lengths = {sequence.shape[0] for sequence in sequences}
    if len(lengths) != 1:
        raise ValueError(f"TCN requires equal sequence lengths, got {sorted(lengths)}")
    return sequences, sequence_ids


def _stack_groups(sequence_values: list[np.ndarray], sequence_ids: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [np.full(len(values), group) for values, group in zip(sequence_values, sequence_ids)]
    )


def _standardize_sequences(
    train_sequences: list[np.ndarray],
    other_sequences: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    stacked = np.vstack(train_sequences)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std < 1e-8] = 1.0
    train_scaled = [(sequence - mean) / std for sequence in train_sequences]
    other_scaled = [(sequence - mean) / std for sequence in other_sequences]
    return train_scaled, other_scaled, mean, std


def _set_deterministic(random_state: int) -> None:
    random.seed(int(random_state))
    np.random.seed(int(random_state))
    torch.manual_seed(int(random_state))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(random_state))
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _make_lightgbm_config(args: argparse.Namespace) -> BaselineRegressorConfig:
    return BaselineRegressorConfig(
        model_type="lightgbm",
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        n_jobs=1,
        lgbm_learning_rate=args.learning_rate,
        lgbm_num_leaves=args.num_leaves,
        lgbm_min_child_samples=args.min_child_samples,
        lgbm_reg_alpha=args.reg_alpha,
        lgbm_reg_lambda=args.reg_lambda,
    )


def _fit_predict_prior(
    x: np.ndarray,
    y: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    config: BaselineRegressorConfig,
    weight_exponent: float,
    smooth_window: int,
) -> np.ndarray:
    sample_weight = np.abs(altitude[train_index]) ** (-float(weight_exponent))
    model = BaselineRegressor(config).fit(
        x[train_index], y[train_index], sample_weight=sample_weight
    )
    prediction = model.predict(x[valid_index])
    if smooth_window > 0:
        prediction = smooth_velocity_sequences(
            prediction, groups[valid_index], smooth_window
        )
    return np.asarray(prediction, dtype=np.float64)


def _inner_oof_prior(
    x: np.ndarray,
    y: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    selected_index: np.ndarray,
    n_splits: int,
    config: BaselineRegressorConfig,
    weight_exponent: float,
    smooth_window: int,
) -> tuple[np.ndarray, list[dict]]:
    selected_groups = groups[selected_index]
    unique_count = int(np.unique(selected_groups).size)
    split_count = min(int(n_splits), unique_count)
    if split_count < 2:
        raise ValueError("inner OOF requires at least two sequences")
    oof = np.full((selected_index.size, 3), np.nan, dtype=np.float64)
    details = []
    splitter = GroupKFold(n_splits=split_count)
    for fold, (local_train, local_valid) in enumerate(
        splitter.split(x[selected_index], y[selected_index], groups=selected_groups),
        start=1,
    ):
        global_train = selected_index[local_train]
        global_valid = selected_index[local_valid]
        oof[local_valid] = _fit_predict_prior(
            x,
            y,
            altitude,
            groups,
            global_train,
            global_valid,
            config,
            weight_exponent,
            smooth_window,
        )
        details.append(
            {
                "fold": fold,
                "train_sequence_ids": np.unique(groups[global_train]).astype(int).tolist(),
                "valid_sequence_ids": np.unique(groups[global_valid]).astype(int).tolist(),
            }
        )
    if not np.all(np.isfinite(oof)):
        raise RuntimeError("inner LightGBM OOF predictions are incomplete")
    return oof, details


def _new_residual_tcn(
    input_dim: int,
    args: argparse.Namespace,
    device: torch.device,
) -> BoundedResidualTCN:
    return BoundedResidualTCN(
        input_dim=input_dim,
        hidden_dim=args.hidden,
        kernel=args.kernel,
        layers=args.layers,
        dropout=args.dropout,
        residual_cap=args.residual_cap,
    ).to(device)


def _score_sequence_predictions(
    predictions: list[np.ndarray],
    labels: list[np.ndarray],
    altitudes: list[np.ndarray],
    sequence_ids: np.ndarray,
) -> float:
    return normalized_velocity_score(
        np.vstack(labels),
        np.vstack(predictions),
        np.concatenate(altitudes),
        _stack_groups(labels, sequence_ids),
    )


def _select_epoch(
    train_input: list[np.ndarray],
    train_residual: list[np.ndarray],
    train_altitude: list[np.ndarray],
    early_input: list[np.ndarray],
    early_prior: list[np.ndarray],
    early_y: list[np.ndarray],
    early_altitude: list[np.ndarray],
    early_groups: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    random_state: int,
) -> tuple[int, float, float, list[dict]]:
    train_scaled, early_scaled, _, _ = _standardize_sequences(
        train_input, early_input
    )
    _set_deterministic(random_state)
    model = _new_residual_tcn(train_scaled[0].shape[1], args, device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.tcn_learning_rate, weight_decay=args.weight_decay
    )

    baseline_score = _score_sequence_predictions(
        early_prior, early_y, early_altitude, early_groups
    )
    best_score = baseline_score
    best_epoch = 0
    patience_left = args.patience
    history = [{"epoch": 0, "train_loss": None, "early_score": baseline_score}]

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_scaled,
            train_residual,
            train_altitude,
            optimizer,
            device,
            batch_size=args.batch_size,
            loss_type=args.loss,
        )
        residual_prediction = predict_sequences(model, early_scaled, device)
        final_prediction = [
            prior + args.residual_scale * residual
            for prior, residual in zip(early_prior, residual_prediction, strict=True)
        ]
        score = _score_sequence_predictions(
            final_prediction, early_y, early_altitude, early_groups
        )
        history.append(
            {"epoch": epoch, "train_loss": float(train_loss), "early_score": score}
        )
        if score < best_score - args.min_delta:
            best_score = score
            best_epoch = epoch
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    return best_epoch, best_score, baseline_score, history


def _train_final_residual(
    train_input: list[np.ndarray],
    train_residual: list[np.ndarray],
    train_altitude: list[np.ndarray],
    valid_input: list[np.ndarray],
    epochs: int,
    args: argparse.Namespace,
    device: torch.device,
    random_state: int,
) -> tuple[np.ndarray, list[float]]:
    train_scaled, valid_scaled, _, _ = _standardize_sequences(
        train_input, valid_input
    )
    _set_deterministic(random_state)
    model = _new_residual_tcn(train_scaled[0].shape[1], args, device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.tcn_learning_rate, weight_decay=args.weight_decay
    )
    losses = []
    for _ in range(int(epochs)):
        losses.append(
            train_one_epoch(
                model,
                train_scaled,
                train_residual,
                train_altitude,
                optimizer,
                device,
                batch_size=args.batch_size,
                loss_type=args.loss,
            )
        )
    return predict_sequences(model, valid_scaled, device), losses


def _sequence_score_rows(
    y: np.ndarray,
    base: np.ndarray,
    tcn: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
) -> list[dict]:
    rows = []
    for group in np.unique(groups):
        mask = groups == group
        base_score = normalized_velocity_score(
            y[mask], base[mask], altitude[mask], groups[mask]
        )
        tcn_score = normalized_velocity_score(
            y[mask], tcn[mask], altitude[mask], groups[mask]
        )
        rows.append(
            {
                "sequence_id": int(group),
                "base_score": base_score,
                "residual_tcn_score": tcn_score,
                "relative_change_vs_base": float(tcn_score / base_score - 1.0),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strict sequence-grouped residual TCN screen over an OOF LightGBM prior."
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(
            "outputs/runs/lightgbm_motion_w2_leaf31_full_cv_20260810/feature_cache.npz"
        ),
    )
    parser.add_argument("--output-json", type=Path, default=Path("outputs/analysis/residual_tcn_cv.json"))
    parser.add_argument("--output-npz", type=Path, default=Path("outputs/analysis/residual_tcn_oof.npz"))
    parser.add_argument("--max-sequences", type=_positive_int)
    parser.add_argument("--sequence-start", type=int, default=0)
    parser.add_argument("--outer-splits", type=_positive_int, default=5)
    parser.add_argument("--inner-splits", type=_positive_int, default=4)
    parser.add_argument("--early-fraction", type=_fraction, default=0.2)
    parser.add_argument("--epochs", type=_positive_int, default=60)
    parser.add_argument("--patience", type=_positive_int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--hidden", type=_positive_int, default=32)
    parser.add_argument("--kernel", type=_positive_int, default=5)
    parser.add_argument("--layers", type=_positive_int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--residual-cap", type=float, default=20.0)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--tcn-learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=_positive_int, default=4)
    parser.add_argument("--loss", choices=("norm", "wmse"), default="norm")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=_positive_int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=_positive_int, default=31)
    parser.add_argument("--min-child-samples", type=_positive_int, default=40)
    parser.add_argument("--reg-alpha", type=float, default=0.0)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--weight-exponent", type=float, default=2.0)
    parser.add_argument("--smooth-window", type=int, default=43)
    args = parser.parse_args()

    if args.outer_splits < 2 or args.inner_splits < 2:
        raise ValueError("outer_splits and inner_splits must be at least two")
    if args.kernel % 2 == 0:
        raise ValueError("kernel must be odd so the TCN preserves sequence length")
    if not np.isfinite(args.dropout) or not 0.0 <= args.dropout < 1.0:
        raise ValueError("dropout must be finite and in [0, 1)")
    if not np.isfinite(args.min_delta) or args.min_delta < 0.0:
        raise ValueError("min_delta must be finite and non-negative")
    if args.smooth_window < 0:
        raise ValueError("smooth_window must be non-negative")
    if not np.isfinite(args.residual_scale) or not 0.0 < args.residual_scale <= 1.0:
        raise ValueError("residual_scale must be finite and in (0, 1]")
    if not args.cache.is_file():
        raise FileNotFoundError(args.cache)

    total_start = perf_counter()
    x, y, altitude, groups, cache_metadata = _load_cache(
        args.cache, args.max_sequences, args.sequence_start
    )
    sequence_count = int(np.unique(groups).size)
    if args.outer_splits > sequence_count:
        raise ValueError("outer_splits exceeds selected sequence count")
    device = torch.device(args.device)
    config = _make_lightgbm_config(args)
    base_oof = np.full_like(y, np.nan, dtype=np.float64)
    tcn_oof = np.full_like(y, np.nan, dtype=np.float64)
    outer_details = []

    outer = GroupKFold(n_splits=args.outer_splits)
    for outer_fold, (outer_train, outer_valid) in enumerate(
        outer.split(x, y, groups=groups), start=1
    ):
        fold_start = perf_counter()
        outer_train_groups = np.unique(groups[outer_train])
        epoch_train_groups, early_groups = split_train_early_groups(
            outer_train_groups,
            args.early_fraction,
            args.random_state + outer_fold,
        )
        epoch_train = _indices_for_groups(groups, epoch_train_groups)
        early_index = _indices_for_groups(groups, early_groups)

        epoch_train_prior, epoch_inner_details = _inner_oof_prior(
            x,
            y,
            altitude,
            groups,
            epoch_train,
            args.inner_splits,
            config,
            args.weight_exponent,
            args.smooth_window,
        )
        early_prior = _fit_predict_prior(
            x,
            y,
            altitude,
            groups,
            epoch_train,
            early_index,
            config,
            args.weight_exponent,
            args.smooth_window,
        )

        epoch_input, _ = _sequence_arrays(
            np.hstack((x[epoch_train], epoch_train_prior)), groups[epoch_train]
        )
        epoch_y, _ = _sequence_arrays(y[epoch_train], groups[epoch_train])
        epoch_z, _ = _sequence_arrays(altitude[epoch_train], groups[epoch_train])
        epoch_residual, _ = _sequence_arrays(
            y[epoch_train] - epoch_train_prior, groups[epoch_train]
        )
        early_input, early_sequence_ids = _sequence_arrays(
            np.hstack((x[early_index], early_prior)), groups[early_index]
        )
        early_prior_seq, _ = _sequence_arrays(early_prior, groups[early_index])
        early_y, _ = _sequence_arrays(y[early_index], groups[early_index])
        early_z, _ = _sequence_arrays(altitude[early_index], groups[early_index])

        best_epoch, best_early_score, early_base_score, history = _select_epoch(
            epoch_input,
            epoch_residual,
            epoch_z,
            early_input,
            early_prior_seq,
            early_y,
            early_z,
            early_sequence_ids,
            args,
            device,
            args.random_state + 100 * outer_fold,
        )

        full_train_prior, full_inner_details = _inner_oof_prior(
            x,
            y,
            altitude,
            groups,
            outer_train,
            args.inner_splits,
            config,
            args.weight_exponent,
            args.smooth_window,
        )
        outer_prior = _fit_predict_prior(
            x,
            y,
            altitude,
            groups,
            outer_train,
            outer_valid,
            config,
            args.weight_exponent,
            args.smooth_window,
        )
        full_input, _ = _sequence_arrays(
            np.hstack((x[outer_train], full_train_prior)), groups[outer_train]
        )
        full_z, _ = _sequence_arrays(altitude[outer_train], groups[outer_train])
        full_residual, _ = _sequence_arrays(
            y[outer_train] - full_train_prior, groups[outer_train]
        )
        outer_input, outer_valid_groups = _sequence_arrays(
            np.hstack((x[outer_valid], outer_prior)), groups[outer_valid]
        )
        residual_prediction, final_losses = _train_final_residual(
            full_input,
            full_residual,
            full_z,
            outer_input,
            best_epoch,
            args,
            device,
            args.random_state + 10_000 + outer_fold,
        )
        residual_flat = residual_prediction.reshape(-1, 3)
        applied_residual = args.residual_scale * residual_flat
        final_prediction = outer_prior + applied_residual
        base_oof[outer_valid] = outer_prior
        tcn_oof[outer_valid] = final_prediction

        base_fold_score = normalized_velocity_score(
            y[outer_valid], outer_prior, altitude[outer_valid], groups[outer_valid]
        )
        tcn_fold_score = normalized_velocity_score(
            y[outer_valid], final_prediction, altitude[outer_valid], groups[outer_valid]
        )
        outer_details.append(
            {
                "outer_fold": outer_fold,
                "outer_train_sequence_ids": outer_train_groups.astype(int).tolist(),
                "epoch_train_sequence_ids": epoch_train_groups.astype(int).tolist(),
                "early_stop_sequence_ids": early_groups.astype(int).tolist(),
                "outer_valid_sequence_ids": outer_valid_groups.astype(int).tolist(),
                "selected_epoch": best_epoch,
                "early_base_score": early_base_score,
                "best_early_residual_tcn_score": best_early_score,
                "outer_base_score": base_fold_score,
                "outer_residual_tcn_score": tcn_fold_score,
                "outer_relative_change_vs_base": float(
                    tcn_fold_score / base_fold_score - 1.0
                ),
                "maximum_absolute_outer_residual": float(
                    np.max(np.abs(applied_residual))
                ),
                "epoch_selection_history": history,
                "epoch_train_inner_oof_folds": epoch_inner_details,
                "full_outer_train_inner_oof_folds": full_inner_details,
                "final_train_losses": [float(value) for value in final_losses],
                "seconds": perf_counter() - fold_start,
            }
        )
        print(
            f"outer_fold={outer_fold} selected_epoch={best_epoch} "
            f"base={base_fold_score:.12f} tcn={tcn_fold_score:.12f}",
            file=sys.stderr,
        )

    if not np.all(np.isfinite(base_oof)) or not np.all(np.isfinite(tcn_oof)):
        raise RuntimeError("outer OOF predictions are incomplete")

    base_score = normalized_velocity_score(y, base_oof, altitude, groups)
    tcn_score = normalized_velocity_score(y, tcn_oof, altitude, groups)
    sequence_rows = _sequence_score_rows(y, base_oof, tcn_oof, altitude, groups)
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete_strict_outer_oof_smoke"
        if args.max_sequences is not None
        else "complete_strict_outer_oof",
        "method": "zero_initialized_bounded_residual_tcn_over_lightgbm",
        "leakage_boundary": (
            "Every outer validation sequence is excluded from LightGBM fitting, "
            "TCN fitting, epoch selection, and normalization. Epoch selection uses "
            "only a sequence-held-out subset of outer training; the final TCN is "
            "retrained for that epoch count on all outer-training sequences using "
            "inner-OOF LightGBM priors."
        ),
        "sample_count": int(y.shape[0]),
        "sequence_count": sequence_count,
        "sequence_ids": np.unique(groups).astype(int).tolist(),
        "base_lightgbm_oof_score": base_score,
        "residual_tcn_oof_score": tcn_score,
        "relative_change_vs_base": float(tcn_score / base_score - 1.0),
        "base_vector_rmse": velocity_vector_rmse(y, base_oof),
        "residual_tcn_vector_rmse": velocity_vector_rmse(y, tcn_oof),
        "improved_sequence_count": int(
            sum(row["residual_tcn_score"] < row["base_score"] for row in sequence_rows)
        ),
        "maximum_absolute_oof_residual": float(np.max(np.abs(tcn_oof - base_oof))),
        "sequence_details": sequence_rows,
        "outer_details": outer_details,
        "cache": {
            "path": str(args.cache),
            "sha256": _sha256(args.cache),
            "metadata": cache_metadata,
            "target_arrays_read": True,
            "usage": "training_and_outer_evaluation_only_under_group_splits",
        },
        "config": {
            "outer_splits": args.outer_splits,
            "inner_splits": args.inner_splits,
            "early_fraction": args.early_fraction,
            "max_sequences": args.max_sequences,
            "sequence_start": args.sequence_start,
            "random_state": args.random_state,
            "lightgbm": asdict(config),
            "weight_exponent": args.weight_exponent,
            "smooth_window": args.smooth_window,
            "tcn": {
                "epochs": args.epochs,
                "patience": args.patience,
                "min_delta": args.min_delta,
                "hidden": args.hidden,
                "kernel": args.kernel,
                "layers": args.layers,
                "dropout": args.dropout,
                "residual_cap": args.residual_cap,
                "residual_scale": args.residual_scale,
                "learning_rate": args.tcn_learning_rate,
                "weight_decay": args.weight_decay,
                "batch_size": args.batch_size,
                "loss": args.loss,
                "zero_initialized_head": True,
            },
        },
        "runtime": {
            "seconds_total": perf_counter() - total_start,
            "python": sys.version,
            "python_executable": sys.executable,
            "numpy": version("numpy"),
            "scikit_learn": version("scikit-learn"),
            "lightgbm": version("lightgbm"),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
        },
        "source_sha256": _source_sha256(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        y_true=y,
        base_oof=base_oof,
        residual_tcn_oof=tcn_oof,
        altitude=altitude,
        groups=groups,
    )
    print(json.dumps({
        "output_json": str(args.output_json),
        "output_npz": str(args.output_npz),
        "base_lightgbm_oof_score": base_score,
        "residual_tcn_oof_score": tcn_score,
        "relative_change_vs_base": result["relative_change_vs_base"],
        "improved_sequence_count": result["improved_sequence_count"],
        "sequence_count": sequence_count,
        "seconds_total": result["runtime"]["seconds_total"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
