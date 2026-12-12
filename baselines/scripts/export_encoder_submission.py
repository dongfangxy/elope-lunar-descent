"""Export a test submission from the frozen encoder head (stage 3, M5).

Retrains the best head variant (from ``head_cv.json``) on the 28 labeled
training sequences, predicts the 65 test sequences, stacks the three-axis
physics fusion (motion vx/vy + physical vz), and writes a validated submission
JSON with provenance metadata.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.event_frames import cache_all_frames
from src.data.io import load_sequence, list_npz_files
from src.features.window_features import (
    _smooth_altitude_vz,
    build_motion_timesurface_features_for_sequence,
)
from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig
from src.models.event_encoder import EventEncoderCNN
from src.models.motion_field import estimate_velocity_sequence
from src.models.pretrain_engine import extract_features
from src.models.smoothing import smooth_velocity_sequences
from src.validation.submission import expected_submission_lengths, validate_submission

SOURCE_FILES = (
    "scripts/export_encoder_submission.py",
    "src/data/event_frames.py",
    "src/models/event_encoder.py",
    "src/models/pretrain_engine.py",
    "src/features/window_features.py",
    "src/models/motion_field.py",
    "src/models/baseline_regressor.py",
)


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def build_aux(seq, vz_phys: np.ndarray) -> np.ndarray:
    ts = seq.timestamps_sec
    rho = np.interp(ts, seq.range_meter[:, 0], seq.range_meter[:, 1])
    pose = seq.traj[:, 6:12]
    return np.column_stack(
        [
            np.log1p(np.clip(rho, 1.0, None)),
            rho,
            pose[:, 0],
            pose[:, 1],
            pose[:, 2],
            pose[:, 3],
            pose[:, 4],
            pose[:, 5],
            vz_phys,
        ]
    ).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--cache", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/frames_cache"))
    parser.add_argument("--encoder", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/encoder_pretrain_state.pt"))
    parser.add_argument("--features", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/head_features.npz"))
    parser.add_argument("--cv-json", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/head_cv.json"))
    parser.add_argument("--variant", type=str, default="", help="hand|enc|enc_hand (default: best from cv-json)")
    parser.add_argument("--window-sec", type=float, default=0.5)
    parser.add_argument("--smooth-window", type=int, default=43)
    parser.add_argument("--weight-exp", type=float, default=2.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    start = perf_counter()

    variant = args.variant
    if not variant:
        with open(args.cv_json, encoding="utf-8") as fh:
            variant = json.load(fh)["best_variant"]
    print(f"using variant={variant}", flush=True)

    with np.load(args.features, allow_pickle=False) as data:
        enc_all = data["enc_all"]
        groups_all = data["groups_all"]
        hand_train = data["hand_train"]
        enc_train = data["enc_train"]
        aux_train = data["aux_train"]
        y_train = data["y_train"]
        altitude_train = data["altitude_train"]
        groups_train = data["groups_train"]
        motion_train = data["motion_train"]
        vz_phys_train = data["vz_phys_train"]

    cfg = BaselineRegressorConfig(
        model_type="lightgbm",
        n_estimators=500,
        lgbm_learning_rate=0.03,
        lgbm_num_leaves=31,
        lgbm_min_child_samples=40,
        lgbm_reg_alpha=0.0,
        lgbm_reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
    )
    variant_cols = {
        "hand": [hand_train.shape[1]],
        "enc": [enc_train.shape[1]],
        "enc_hand": [enc_train.shape[1], hand_train.shape[1]],
    }
    if variant == "hand":
        x_train = hand_train
    elif variant == "enc":
        x_train = enc_train
    elif variant == "enc_hand":
        x_train = np.hstack([enc_train, hand_train])
    else:
        raise ValueError(f"unknown variant {variant}")
    x_train = np.hstack([x_train, aux_train])

    model = BaselineRegressor(cfg).fit(
        x_train, y_train,
        sample_weight=np.abs(altitude_train) ** (-args.weight_exp),
    )

    test_dir = args.dataset_root / "test"
    test_files = list_npz_files(test_dir)
    submission: dict[str, dict[str, list[float]]] = {}
    per_seq_meta: dict[str, dict] = {}
    for fp in test_files:
        gid = int(fp.stem)
        seq = load_sequence(fp)
        hand = build_motion_timesurface_features_for_sequence(
            seq, window_sec=args.window_sec, tau=0.05, motion_cap=200
        )
        vz_phys = _smooth_altitude_vz(seq, window=51)
        aux = build_aux(seq, vz_phys)
        enc = enc_all[groups_all == gid]
        if variant == "hand":
            x = hand
        elif variant == "enc":
            x = enc
        else:
            x = np.hstack([enc, hand])
        x = np.hstack([x, aux])
        pred = model.predict(x)
        pred = smooth_velocity_sequences(pred, np.zeros(pred.shape[0]), args.smooth_window)
        motion = np.clip(estimate_velocity_sequence(seq, window_sec=0.3), -200, 200)
        pred[:, 0] = 0.4 * motion[:, 0] + 0.6 * pred[:, 0]
        pred[:, 1] = 0.4 * motion[:, 1] + 0.6 * pred[:, 1]
        pred[:, 2] = 0.5 * vz_phys + 0.5 * pred[:, 2]
        submission[str(gid)] = {
            "vx": pred[:, 0].astype(float).tolist(),
            "vy": pred[:, 1].astype(float).tolist(),
            "vz": pred[:, 2].astype(float).tolist(),
        }
        per_seq_meta[str(gid)] = {"n": int(pred.shape[0])}
        print(f"seq {gid} done", flush=True)

    expected_lengths = expected_submission_lengths(test_dir)
    validate_submission(submission, expected_lengths)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(submission, ensure_ascii=False), encoding="utf-8")
    metadata = {
        "schema_version": 1,
        "stage": "3_pretrained_event_encoder_submission",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "blend_formula": "vx,vy=0.4*motion+0.6*model; vz=0.5*physical+0.5*model",
        "model": asdict(cfg),
        "window_sec": args.window_sec,
        "smooth_window": args.smooth_window,
        "weight_exp": args.weight_exp,
        "sequence_count": len(submission),
        "timestamp_count": sum(len(row["vz"]) for row in submission.values()),
        "per_sequence": per_seq_meta,
        "runtime": {
            "seconds_total": perf_counter() - start,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
        },
        "source_sha256": _source_sha256(),
    }
    metadata_path = args.metadata_json or args.output_json.with_suffix(".meta.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"saved={args.output_json}")
    print(f"metadata={metadata_path}")


if __name__ == "__main__":
    main()
