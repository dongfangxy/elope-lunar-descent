from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from sklearn.model_selection import GroupKFold

from src.data.io import list_npz_files, load_sequence
from src.features.window_features import (
    build_enhanced_features_for_sequence,
    build_features_for_sequence,
    build_labels_for_sequence,
    build_timesurface_features_for_sequence,
)
from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig
from src.models.sequence_lstm import (
    SequenceVelocityLSTM,
    SequenceVelocityTCN,
    train_one_epoch,
    predict_sequences,
)
from src.validation.metrics import normalized_velocity_score, velocity_vector_rmse

FEATURE_BUILDERS = {
    "baseline": build_features_for_sequence,
    "enhanced": build_enhanced_features_for_sequence,
    "timesurface": build_timesurface_features_for_sequence,
}


def _build_sequence_data(
    files: list[Path],
    features: str,
    window_sec: float,
    flow_grid_size: int,
    flow_tau: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[int]]:
    builder = FEATURE_BUILDERS[features]
    seq_x: list[np.ndarray] = []
    seq_y: list[np.ndarray] = []
    seq_z: list[np.ndarray] = []
    seq_g: list[int] = []
    for fp in files:
        seq = load_sequence(fp)
        if features == "timesurface":
            x = builder(seq, window_sec=window_sec, tau=flow_tau)
        elif features == "enhanced":
            x = builder(seq, window_sec=window_sec, grid_size=flow_grid_size)
        else:
            x = builder(seq, window_sec=window_sec)
        seq_x.append(x)
        seq_y.append(build_labels_for_sequence(seq))
        seq_z.append(np.abs(seq.traj[:, 2]))
        seq_g.append(int(seq.sequence_id))
    return seq_x, seq_y, seq_z, seq_g


def _standardize(
    sequences: list[np.ndarray],
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    if mean is None:
        all_x = np.vstack(sequences)
        mean = all_x.mean(axis=0)
        std = all_x.std(axis=0)
        std[std < 1e-8] = 1.0
    return [(x - mean) / std for x in sequences], mean, std


def _normalized_score(
    pred: np.ndarray, y_true: np.ndarray, altitude: np.ndarray, groups: np.ndarray
) -> float:
    return normalized_velocity_score(
        y_true, pred, altitude, groups
    )


def _rf_baselines(
    seq_x: list[np.ndarray],
    seq_y: list[np.ndarray],
    seq_g: list[int],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """OOF RF baselines for training sequences + holdout baselines for validation.

    Training-sequence baselines come from an inner GroupKFold so the LSTM never
    sees a baseline produced by a forest trained on the same sequence.
    """
    cfg = BaselineRegressorConfig(random_state=seed, n_jobs=-1)

    def fit_predict(tr_sel, pr_sel):
        x_tr = np.vstack([seq_x[i] for i in tr_sel])
        y_tr = np.vstack([seq_y[i] for i in tr_sel])
        model = BaselineRegressor(cfg).fit(x_tr, y_tr)
        return [model.predict(seq_x[i]) for i in pr_sel]

    train_base: list[np.ndarray | None] = [None] * len(tr_idx)
    tr_idx_list = list(tr_idx)
    tr_arr = np.array(tr_idx_list)
    if len(tr_idx_list) >= 3:
        inner = GroupKFold(n_splits=min(3, len(tr_idx_list)))
        for _, (it_tr, it_va) in enumerate(inner.split(tr_arr, groups=tr_arr)):
            preds = fit_predict(tr_arr[it_tr], tr_arr[it_va])
            for local_i, global_i in enumerate(it_va):
                train_base[global_i] = preds[local_i]
    # fill any missing with the full-train RF
    missing = [i for i in range(len(tr_idx_list)) if train_base[i] is None]
    if missing:
        preds = fit_predict(tr_arr, tr_arr[missing])
        for local_i, global_i in enumerate(missing):
            train_base[global_i] = preds[local_i]

    valid_base = fit_predict(tr_idx, va_idx)
    return [b for b in train_base if b is not None], valid_base


def _train_fold(
    train_x: list[np.ndarray],
    train_y: list[np.ndarray],
    train_z: list[np.ndarray],
    valid_x: list[np.ndarray],
    valid_y: list[np.ndarray],
    valid_z: list[np.ndarray],
    valid_groups: np.ndarray,
    args,
    device: torch.device,
    train_base: list[np.ndarray] | None = None,
    valid_base: list[np.ndarray] | None = None,
) -> np.ndarray:
    if train_base is not None:
        train_x = [np.hstack([x, b]) for x, b in zip(train_x, train_base)]
    if valid_base is not None:
        valid_x = [np.hstack([x, b]) for x, b in zip(valid_x, valid_base)]
    train_x_s, mean, std = _standardize(train_x)
    valid_x_s, _, _ = _standardize(valid_x, mean, std)

    if args.model == "tcn":
        model = SequenceVelocityTCN(
            input_dim=train_x_s[0].shape[1],
            hidden_dim=args.hidden,
            kernel=args.kernel,
            layers=args.tcn_layers,
            dropout=args.dropout,
        ).to(device)
    else:
        model = SequenceVelocityLSTM(
            input_dim=train_x_s[0].shape[1],
            hidden_dim=args.hidden,
            num_layers=args.layers,
            dropout=args.dropout,
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience
    )

    valid_y_arr = np.vstack(valid_y)
    valid_z_arr = np.concatenate(valid_z)
    valid_groups_arr = np.concatenate(
        [np.full(len(y), g) for y, g in zip(valid_y, valid_groups)]
    )
    best_score = float("inf")
    best_pred: np.ndarray | None = None
    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model,
            train_x_s,
            train_y,
            train_z,
            optimizer,
            device,
            batch_size=args.batch_size,
            loss_type=args.loss,
        )
        with torch.no_grad():
            pred = predict_sequences(model, valid_x_s, device)
        score = _normalized_score(pred.reshape(-1, 3), valid_y_arr, valid_z_arr, valid_groups_arr)
        scheduler.step(score)
        if score < best_score - 1e-6:
            best_score = score
            best_pred = pred.copy()
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    return best_pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--window-sec", type=float, default=0.2)
    parser.add_argument(
        "--features", type=str, choices=tuple(FEATURE_BUILDERS), default="timesurface"
    )
    parser.add_argument("--flow-grid-size", type=int, default=8)
    parser.add_argument("--flow-tau", type=float, default=0.05)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--model", type=str, choices=["lstm", "tcn"], default="lstm")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--kernel", type=int, default=5, help="TCN kernel size")
    parser.add_argument("--tcn-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr-patience", type=int, default=8)
    parser.add_argument("--loss", type=str, choices=["norm", "wmse"], default="norm")
    parser.add_argument(
        "--rf-baseline",
        action="store_true",
        help="concatenate OOF random-forest velocity predictions as LSTM inputs "
             "(residual learning)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1, help="number of seeds to average")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/lstm_cv_result.json"))
    parser.add_argument("--output-npz", type=Path, default=Path("outputs/lstm_cv_oof.npz"))
    args = parser.parse_args()

    train_dir = args.dataset_root / "train"
    files = list_npz_files(train_dir)
    if not files:
        raise FileNotFoundError(f"No training NPZ files found in {train_dir}")
    if args.max_sequences is not None:
        files = files[: args.max_sequences]
    if len(files) < args.n_splits:
        raise ValueError("n_splits exceeds number of sequences")

    seq_x, seq_y, seq_z, seq_g = _build_sequence_data(
        files, args.features, args.window_sec, args.flow_grid_size, args.flow_tau
    )
    groups = np.array(seq_g)
    device = torch.device(args.device)

    gkf = GroupKFold(n_splits=args.n_splits)
    splits = list(gkf.split(np.zeros(len(files)), groups=groups))

    oof = np.full((sum(len(s) for s in seq_y), 3), np.nan)
    # global row offset of each sequence within the concatenated arrays
    row_offsets = np.cumsum([0] + [len(y) for y in seq_y])[:-1]

    fold_scores = []
    fold_details = []

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        tr_x = [seq_x[i] for i in tr_idx]
        tr_y = [seq_y[i] for i in tr_idx]
        tr_z = [seq_z[i] for i in tr_idx]
        va_x = [seq_x[i] for i in va_idx]
        va_y = [seq_y[i] for i in va_idx]
        va_z = [seq_z[i] for i in va_idx]
        va_groups = groups[va_idx]

        preds = []
        for seed in range(args.seeds):
            torch.manual_seed(args.seed * 100 + seed)
            np.random.seed(args.seed * 100 + seed)
            base_tr, base_va = (None, None)
            if args.rf_baseline:
                base_tr, base_va = _rf_baselines(
                    seq_x, seq_y, seq_g, tr_idx, va_idx, seed
                )
            pred = _train_fold(
                tr_x, tr_y, tr_z, va_x, va_y, va_z, va_groups, args, device,
                train_base=base_tr, valid_base=base_va,
            )
            if pred is not None:
                preds.append(pred)
        if not preds:
            raise RuntimeError(f"fold {fold}: no predictions")
        pred = np.mean(preds, axis=0)

        pred_flat = pred.reshape(-1, 3)  # (B*T, 3)
        va_y_arr = np.vstack(va_y)
        va_z_arr = np.concatenate(va_z)
        va_groups_arr = np.concatenate(
            [np.full(len(y), g) for y, g in zip(va_y, va_groups)]
        )
        fold_score = _normalized_score(pred_flat, va_y_arr, va_z_arr, va_groups_arr)
        fold_rmse = velocity_vector_rmse(va_y_arr, pred_flat)
        fold_scores.append(fold_score)
        fold_details.append(
            {
                "fold": fold,
                "train_sequence_ids": [int(files[i].stem) for i in tr_idx],
                "valid_sequence_ids": [int(files[i].stem) for i in va_idx],
                "normalized_score": fold_score,
                "vector_rmse": fold_rmse,
            }
        )
        # write predictions into the OOF array
        for j, si in enumerate(va_idx):
            start = row_offsets[si]
            oof[start : start + len(seq_y[si])] = pred[j]

    y_all = np.concatenate(seq_y)
    z_all = np.concatenate(seq_z)
    groups_all = np.concatenate(
        [np.full(len(y), g) for y, g in zip(seq_y, seq_g)]
    )
    mean_score = normalized_velocity_score(y_all, oof, z_all, groups_all)

    result = {
        "model": "SequenceVelocityLSTM",
        "metric_name": "normalized_velocity_error",
        "fold_scores": fold_scores,
        "mean_score": mean_score,
        "mean_vector_rmse": velocity_vector_rmse(y_all, oof),
        "fold_details": fold_details,
        "run_config": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "features": args.features,
            "window_sec": args.window_sec,
            "flow_grid_size": args.flow_grid_size,
            "flow_tau": args.flow_tau,
            "n_splits": args.n_splits,
            "epochs": args.epochs,
            "model": args.model,
            "hidden": args.hidden,
            "layers": args.layers,
            "kernel": args.kernel,
            "tcn_layers": args.tcn_layers,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "patience": args.patience,
            "seeds": args.seeds,
            "rf_baseline": args.rf_baseline,
            "device": str(device),
            "train_sequence_ids": [int(fp.stem) for fp in files],
            "feature_count": int(seq_x[0].shape[1]),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz, y_true=y_all, y_pred=oof, altitude=z_all, groups=groups_all
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
