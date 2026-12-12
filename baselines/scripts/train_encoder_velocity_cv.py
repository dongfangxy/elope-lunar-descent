"""Strict CV evaluation of the frozen encoder velocity head (stage 3, M4).

Builds three feature variants for the 28 labeled training sequences under the
*same* GroupKFold split:
  - hand: 0.5s-window motion_timesurface features (71 dims) + aux
  - enc:  frozen-encoder features (256) + aux
  - enc_hand: both + aux
Each is scored with the existing LightGBM regressor (weight_exp=2, smooth 43),
then the three-axis physics fusion (motion vx/vy + physical vz) is stacked on
the best variant's OOF.  Output is a provenance-complete JSON.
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
from src.models.baseline_regressor import BaselineRegressorConfig
from src.models.event_encoder import EventEncoderCNN
from src.models.motion_field import estimate_velocity_sequence
from src.models.pretrain_engine import extract_features
from src.models.smoothing import smooth_velocity_sequences
from src.validation.cv import group_cv_eval
from src.validation.metrics import normalized_velocity_score

SOURCE_FILES = (
    "scripts/train_encoder_velocity_cv.py",
    "src/data/event_frames.py",
    "src/models/event_encoder.py",
    "src/models/pretrain_engine.py",
    "src/features/window_features.py",
    "src/models/motion_field.py",
    "src/models/baseline_regressor.py",
    "src/validation/cv.py",
)


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def build_aux(seq, vz_phys: np.ndarray) -> np.ndarray:
    """Per-timestamp aux vector from visible inputs only."""
    ts = seq.timestamps_sec
    rho = np.interp(ts, seq.range_meter[:, 0], seq.range_meter[:, 1])
    pose = seq.traj[:, 6:12]
    aux = np.column_stack(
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
    )
    return aux.astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--cache", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/frames_cache"))
    parser.add_argument("--encoder", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/encoder_pretrain_state.pt"))
    parser.add_argument("--window-sec", type=float, default=0.5)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--smooth-window", type=int, default=43)
    parser.add_argument("--weight-exp", type=float, default=2.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/head_cv.json"))
    parser.add_argument("--output-features", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/head_features.npz"))
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    start = perf_counter()

    # Ensure cache exists (120 timestamps, all sequences).
    if not args.cache.exists():
        cache_all_frames(
            args.dataset_root, args.cache, args.cache.parent / f"{args.cache.name}.meta.json",
            window_sec=args.window_sec, size=128, gaussian_sigma=1.2,
        )

    checkpoint = torch.load(args.encoder, map_location="cpu")
    encoder = EventEncoderCNN(**checkpoint["config"])
    encoder.load_state_dict(checkpoint["encoder_state"])
    encoder.to(device)
    encoder.eval()
    feats_all, groups_all, phase_all = extract_features(encoder, args.cache, device)

    # Reuse hand/motion/aux from a previous run if present (enc is re-extracted).
    reuse = None
    if args.output_features is not None and args.output_features.exists():
        with np.load(args.output_features, allow_pickle=False) as data:
            keys = ["hand_train", "motion_train", "aux_train", "y_train",
                    "altitude_train", "groups_train", "vz_phys_train"]
            if all(k in data for k in keys):
                reuse = {
                    "x_hand": data["hand_train"].astype(np.float64),
                    "motion": data["motion_train"].astype(np.float64),
                    "aux": data["aux_train"].astype(np.float64),
                    "y": data["y_train"].astype(np.float64),
                    "altitude": data["altitude_train"].astype(np.float64),
                    "groups": data["groups_train"].astype(np.int64),
                    "vz_phys": data["vz_phys_train"].astype(np.float64),
                }

    x_hand_list = []
    x_enc_list = []
    aux_list = []
    y_list = []
    alt_list = []
    g_list = []
    motion_list = []
    vz_phys_list = []
    train_files = list_npz_files(args.dataset_root / "train")
    for fp in train_files:
        if reuse is not None:
            break
        gid = int(fp.stem)
        seq = load_sequence(fp)
        hand = build_motion_timesurface_features_for_sequence(
            seq, window_sec=args.window_sec, tau=0.05, motion_cap=200
        )
        vz_phys = _smooth_altitude_vz(seq, window=51)
        aux = build_aux(seq, vz_phys)
        mask = groups_all == gid
        enc = feats_all[mask]
        if enc.shape[0] != hand.shape[0]:
            raise ValueError(f"feature count mismatch for seq {gid}")
        motion = np.clip(estimate_velocity_sequence(seq, window_sec=0.3), -200, 200)
        x_hand_list.append(hand)
        x_enc_list.append(enc)
        aux_list.append(aux)
        y_list.append(seq.traj[:, 3:6])
        alt_list.append(seq.traj[:, 2])
        g_list.append(np.full(hand.shape[0], gid, dtype=np.int64))
        motion_list.append(motion)
        vz_phys_list.append(vz_phys)
        print(f"seq {gid}: hand{hand.shape} enc{enc.shape}", flush=True)

    if reuse is not None:
        y = reuse["y"]
        altitude = reuse["altitude"]
        groups = reuse["groups"]
        x_hand = reuse["x_hand"]
        aux = reuse["aux"]
        motion = reuse["motion"]
        vz_phys = reuse["vz_phys"]
        x_enc = np.vstack([feats_all[groups_all == g] for g in np.unique(groups)])
    else:
        y = np.vstack(y_list)
        altitude = np.concatenate(alt_list)
        groups = np.concatenate(g_list)
        x_hand = np.vstack(x_hand_list)
        x_enc = np.vstack(x_enc_list)
        aux = np.vstack(aux_list)
        motion = np.vstack(motion_list)
        vz_phys = np.concatenate(vz_phys_list)

    variants = {
        "hand": np.hstack([x_hand, aux]),
        "enc": np.hstack([x_enc, aux]),
        "enc_hand": np.hstack([x_enc, x_hand, aux]),
    }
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

    oof_scores = {}
    oofs = {}
    for name, xin in variants.items():
        result = group_cv_eval(
            xin, y, altitude, groups, n_splits=args.n_splits, cfg=cfg,
            return_oof=True, weight_exponent=args.weight_exp,
        )
        oof = np.asarray(result.pop("oof_pred"), dtype=np.float64)
        oof_s = smooth_velocity_sequences(oof, groups, args.smooth_window)
        score = normalized_velocity_score(y, oof_s, altitude, groups)
        oof_scores[name] = score
        oofs[name] = oof_s
        print(f"variant {name}: {score:.6f}", flush=True)

    # Physics fusion stacked on the best variant's smoothed OOF.
    best_name = min(oof_scores, key=oof_scores.get)
    pred = oofs[best_name].copy()
    pred[:, 0] = 0.4 * motion[:, 0] + 0.6 * pred[:, 0]
    pred[:, 1] = 0.4 * motion[:, 1] + 0.6 * pred[:, 1]
    pred[:, 2] = 0.5 * vz_phys + 0.5 * pred[:, 2]
    fused_score = normalized_velocity_score(y, pred, altitude, groups)
    print(f"fused (on {best_name}): {fused_score:.6f}")

    payload = {
        "schema_version": 1,
        "stage": "3_pretrained_event_encoder_head_cv",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "leakage_boundary": (
            "encoder pretrained on visible inputs of all sequences (no labels); "
            "head evaluated with GroupKFold on 28 labeled train sequences only; "
            "feature scaling/params fit per fold"
        ),
        "window_sec": args.window_sec,
        "variant_scores": oof_scores,
        "best_variant": best_name,
        "fused_score": fused_score,
        "fusion": {"vxvy_motion_weight": 0.4, "vz_physical_weight": 0.5, "motion_window": 0.3},
        "model": asdict(cfg),
        "smooth_window": args.smooth_window,
        "weight_exp": args.weight_exp,
        "n_splits": args.n_splits,
        "sample_count": int(y.shape[0]),
        "sequence_count": int(np.unique(groups).size),
        "runtime": {
            "seconds_total": perf_counter() - start,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
        },
        "source_sha256": _source_sha256(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.output_features is not None:
        np.savez_compressed(
            args.output_features,
            enc_all=feats_all.astype(np.float32),
            groups_all=groups_all,
            phase_all=phase_all,
            hand_train=x_hand.astype(np.float32),
            enc_train=x_enc.astype(np.float32),
            aux_train=aux,
            y_train=y,
            altitude_train=altitude,
            groups_train=groups,
            motion_train=motion,
            vz_phys_train=vz_phys,
        )
        print(f"saved features={args.output_features}")
    print(f"saved={args.output_json}")


if __name__ == "__main__":
    main()
