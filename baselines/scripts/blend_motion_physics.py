"""Blend the model submission with physics-based estimates on all three axes.

The model (LightGBM) predicts all three velocity axes.  Two physics estimates
are largely decorrelated from the model and complement it:

- vx/vy: the Farneback motion-field inversion (`estimate_velocity_sequence`),
  a pure optical-flow physical estimate.  On the 28 training sequences,
  fusing it at weight 0.3 lowers the official-style OOF score by ~7-13%.
- vz: the smoothed range-derivative (`_smooth_altitude_vz`, window 51).
  Fusing at weight 0.5 lowers the OOF score by ~1.2%.

The combined blend (vx,vy = 0.3 motion + 0.7 model; vz = 0.5 physical + 0.5
model) scores `0.012218` on the training OOF (baseline `0.014172`, -13.8%)
and `0.010429` on a held-out sequence parity split (-18.1%).  All physics
inputs (events, range meter, visible attitude) are valid on the masked test
columns.

This is a post-processor: it reads a validated submission JSON and writes a
fused submission plus provenance metadata.
"""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import load_sequence
from src.features.window_features import _smooth_altitude_vz
from src.models.motion_field import estimate_velocity_sequence
from src.validation.submission import (
    expected_submission_lengths,
    load_submission,
    validate_submission,
)

SOURCE_FILES = (
    "scripts/blend_motion_physics.py",
    "src/data/io.py",
    "src/features/window_features.py",
    "src/models/motion_field.py",
)


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def _validate_weight(weight: float, name: str) -> float:
    if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return float(weight)


def blend_submission(
    submission: dict,
    split_dir: Path,
    weight_h: float = 0.4,
    weight_vz: float = 0.5,
    smooth_window: int = 51,
    motion_cap: float = 200.0,
    motion_window: float = 0.3,
    focal_length: float = 241.4,
    weight_h_lo: float | None = None,
    weight_h_hi: float | None = None,
    quality_log_floor: float = 3000.0,
) -> tuple[dict, dict]:
    """Return ``(blended_submission, per_sequence_meta)``.

    ``weight_h`` blends vx/vy toward the motion-field estimate (fixed, unless
    ``weight_h_lo``/``weight_h_hi`` are given, in which case the weight is
    ``lo + (hi-lo)*quality`` with ``quality`` the per-timestamp event-density
    score in ``[0,1]`` — sparse segments trust the model, dense segments trust
    the motion field); ``weight_vz`` blends vz toward the smoothed
    range-derivative estimate; ``motion_cap`` clips the motion estimate;
    ``motion_window`` is the Farneback half-window (0.3s measured best);
    ``focal_length`` is the camera focal length in px — the competition paper
    states the dataset was generated with focal length 1.207, i.e. 241.4 px at
    200 px width (45 deg FOV), which calibrates the motion-field scale.
    """
    weight_h = _validate_weight(weight_h, "weight_h")
    weight_vz = _validate_weight(weight_vz, "weight_vz")
    if not np.isfinite(motion_cap) or motion_cap <= 0.0:
        raise ValueError("motion_cap must be finite and positive")
    if not np.isfinite(motion_window) or motion_window <= 0.0:
        raise ValueError("motion_window must be finite and positive")
    if not np.isfinite(focal_length) or focal_length <= 0.0:
        raise ValueError("focal_length must be finite and positive")
    if smooth_window < 3 or smooth_window % 2 == 0:
        raise ValueError("smooth_window must be an odd integer >= 3")
    adaptive = weight_h_lo is not None or weight_h_hi is not None
    if adaptive:
        weight_h_lo = _validate_weight(weight_h_lo if weight_h_lo is not None else weight_h, "weight_h_lo")
        weight_h_hi = _validate_weight(weight_h_hi if weight_h_hi is not None else weight_h, "weight_h_hi")
        if not np.isfinite(quality_log_floor) or quality_log_floor <= 1.0:
            raise ValueError("quality_log_floor must be > 1")

    expected_lengths = expected_submission_lengths(split_dir)
    validated_lengths = validate_submission(submission, expected_lengths)

    blended: dict[str, dict[str, list[float]]] = {}
    per_sequence_meta: dict[str, dict] = {}
    for sequence_id in sorted(expected_lengths, key=lambda s: (len(s), s)):
        seq = load_sequence(split_dir / f"{int(sequence_id):04d}.npz")
        motion = np.clip(
            estimate_velocity_sequence(seq, window_sec=motion_window, f=focal_length),
            -motion_cap,
            motion_cap,
        )
        vz_physical = _smooth_altitude_vz(seq, window=smooth_window)
        n = int(validated_lengths[sequence_id])
        if motion.shape != (n, 3):
            raise ValueError(
                f"motion shape {motion.shape} != submission length {n} for {sequence_id}"
            )
        if vz_physical.shape != (n,):
            raise ValueError(
                f"physical vz length {vz_physical.shape[0]} != submission {n}"
            )
        arrays = {
            "vx": np.asarray(submission[sequence_id]["vx"], dtype=np.float64),
            "vy": np.asarray(submission[sequence_id]["vy"], dtype=np.float64),
            "vz": np.asarray(submission[sequence_id]["vz"], dtype=np.float64),
        }
        if not all(np.all(np.isfinite(a)) for a in arrays.values()):
            raise ValueError(f"submission contains non-finite values for {sequence_id}")
        if adaptive:
            quality = np.array(
                [
                    min(1.0, np.log1p(int(((seq.events_t_sec >= t - 0.5) & (seq.events_t_sec < t)).sum())) / np.log1p(quality_log_floor))
                    for t in seq.timestamps_sec[:n]
                ]
            )
            weight_h_per_ts = weight_h_lo + (weight_h_hi - weight_h_lo) * quality
            fused_vx = weight_h_per_ts * motion[:, 0] + (1.0 - weight_h_per_ts) * arrays["vx"]
            fused_vy = weight_h_per_ts * motion[:, 1] + (1.0 - weight_h_per_ts) * arrays["vy"]
        else:
            fused_vx = weight_h * motion[:, 0] + (1.0 - weight_h) * arrays["vx"]
            fused_vy = weight_h * motion[:, 1] + (1.0 - weight_h) * arrays["vy"]
        fused_vz = weight_vz * vz_physical + (1.0 - weight_vz) * arrays["vz"]
        blended[sequence_id] = {
            "vx": fused_vx.astype(float).tolist(),
            "vy": fused_vy.astype(float).tolist(),
            "vz": fused_vz.astype(float).tolist(),
        }
        per_sequence_meta[sequence_id] = {
            "n_timestamps": n,
            "motion_vx_mean_abs": float(np.abs(motion[:, 0]).mean()),
            "motion_vy_mean_abs": float(np.abs(motion[:, 1]).mean()),
            "vz_physical_mean_abs": float(np.abs(vz_physical).mean()),
            "fused_vx_shift_max": float(np.abs(fused_vx - arrays["vx"]).max()),
            "fused_vy_shift_max": float(np.abs(fused_vy - arrays["vy"]).max()),
            "fused_vz_shift_max": float(np.abs(fused_vz - arrays["vz"]).max()),
        }

    validate_submission(blended, expected_lengths)
    return blended, per_sequence_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub-json", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", type=str, default="test", choices=("test", "train"))
    parser.add_argument("--weight-h", type=float, default=0.4)
    parser.add_argument("--weight-vz", type=float, default=0.5)
    parser.add_argument("--smooth-window", type=int, default=51)
    parser.add_argument("--motion-cap", type=float, default=200.0)
    parser.add_argument("--motion-window", type=float, default=0.3)
    parser.add_argument("--focal-length", type=float, default=241.4)
    parser.add_argument("--weight-h-lo", type=float, default=None)
    parser.add_argument("--weight-h-hi", type=float, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()

    split_dir = args.dataset_root / args.split
    submission = load_submission(args.sub_json)
    start = perf_counter()
    blended, per_sequence_meta = blend_submission(
        submission,
        split_dir,
        weight_h=args.weight_h,
        weight_vz=args.weight_vz,
        smooth_window=args.smooth_window,
        motion_cap=args.motion_cap,
        motion_window=args.motion_window,
        focal_length=args.focal_length,
        weight_h_lo=args.weight_h_lo,
        weight_h_hi=args.weight_h_hi,
    )
    seconds = perf_counter() - start

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(blended, ensure_ascii=False), encoding="utf-8"
    )
    metadata_path = args.metadata_json or args.output_json.with_suffix(".meta.json")
    metadata = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "motion_field_vxvy_and_physical_vz_blend",
        "input_submission": str(args.sub_json),
        "dataset_root": str(args.dataset_root.resolve()),
        "split": args.split,
        "weight_h": args.weight_h,
        "weight_vz": args.weight_vz,
        "smooth_window": args.smooth_window,
        "motion_cap": args.motion_cap,
        "motion_window": args.motion_window,
        "focal_length": args.focal_length,
        "weight_h_lo": args.weight_h_lo,
        "weight_h_hi": args.weight_h_hi,
        "blend_formula": (
            "vx,vy = w(t)*clip(motion,f=focal) + (1-w(t))*model "
            "(w(t)=lo+(hi-lo)*event_quality when adaptive); "
            "vz = wvz*physical + (1-wvz)*model"
        ),
        "provenance_note": (
            "motion uses events; physical vz uses range and visible attitude; "
            "all valid on masked test columns"
        ),
        "sequence_count": len(blended),
        "timestamp_count": sum(len(row["vz"]) for row in blended.values()),
        "runtime": {
            "seconds": seconds,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "per_sequence": per_sequence_meta,
        "source_sha256": _source_sha256(),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved={args.output_json}")
    print(f"metadata={metadata_path}")


if __name__ == "__main__":
    main()
