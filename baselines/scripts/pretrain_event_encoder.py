"""Build the frame cache and self-supervised pretrain the event encoder.

Stage 3, M2/M3.  Builds the event-frame cache for all train+test sequences
(using only visible events/range/IMU), pretrains ``EventEncoderCNN`` with a
next-frame prediction task, and saves the frozen encoder with provenance.
"""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.data.event_frames import cache_all_frames
from src.models.pretrain_engine import pretrain_encoder

SOURCE_FILES = (
    "scripts/pretrain_event_encoder.py",
    "src/data/event_frames.py",
    "src/models/event_encoder.py",
    "src/models/pretrain_engine.py",
)


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--cache", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/frames_cache"))
    parser.add_argument("--cache-meta", type=Path)
    parser.add_argument("--window-sec", type=float, default=0.5)
    parser.add_argument("--n-frames", type=int, default=5)
    parser.add_argument("--frame-sec", type=float, default=0.1)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--gaussian-sigma", type=float, default=1.2)
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-encoder", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/encoder_pretrain_state.pt"))
    parser.add_argument("--output-meta", type=Path,
                        default=Path("outputs/runs/event_encoder_pretrain/encoder_pretrain_meta.json"))
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    cache_meta_path = args.cache_meta or args.cache.parent / f"{args.cache.name}.meta.json"

    start = perf_counter()
    if not args.cache.exists():
        print(f"building frame cache -> {args.cache}", flush=True)
        cache_all_frames(
            args.dataset_root,
            args.cache,
            cache_meta_path,
            window_sec=args.window_sec,
            n_frames=args.n_frames,
            size=args.size,
            gaussian_sigma=args.gaussian_sigma,
            frame_sec=args.frame_sec,
            max_sequences=args.max_sequences or None,
        )
    else:
        print(f"using existing cache {args.cache}", flush=True)

    print(f"pretraining encoder on {device} ({args.epochs} epochs)", flush=True)
    encoder, history = pretrain_encoder(
        args.cache,
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        random_state=args.random_state,
        hidden=args.hidden,
    )
    args.output_encoder.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder_state": encoder.state_dict(),
            "config": {
                "in_channels": args.n_frames,
                "hidden": args.hidden,
                "base": 32,
                "dropout": 0.1,
            },
        },
        args.output_encoder,
    )
    meta = {
        "schema_version": 1,
        "stage": "3_pretrained_event_encoder",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "leakage_boundary": (
            "pretraining uses only visible events/range/imu of all sequences; "
            "never traj[:,0:6] or any test label"
        ),
        "cache": str(args.cache),
        "device": str(device),
        "pretrain": {
            "window_sec": args.window_sec,
            "n_frames": args.n_frames,
            "frame_sec": args.frame_sec,
            "size": args.size,
            "gaussian_sigma": args.gaussian_sigma,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "hidden": args.hidden,
            "random_state": args.random_state,
            "task": "next_frame_prediction",
            "final_train_loss": float(history[-1]) if history else None,
            "train_loss_history": history,
        },
        "runtime": {
            "seconds_total": perf_counter() - start,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "source_sha256": _source_sha256(),
    }
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)
    args.output_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved encoder={args.output_encoder}")
    print(f"saved meta={args.output_meta}")


if __name__ == "__main__":
    main()
