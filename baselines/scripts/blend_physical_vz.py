"""Blend the LightGBM submission's vz axis with a physical range-derivative vz.

The range meter measures distance to the lunar surface along the camera
optical axis; differentiated (with IMU-attitude correction) it gives a
near-ground-truth vertical velocity.  Empirically on the 28 training sequences
(5-fold group OOF, LightGBM deployment prior) fusing the smoothed physical vz
with the model's vz at equal weight lowers the official-style score from
`0.014172` to `0.013997` (-1.23%), and the improvement is robust to the
smoothing window (41-61) and weight (0.4-0.6).

This script is a post-processor: it reads a validated submission JSON, replaces
each sequence's vz with ``w_phy * vz_physical + (1 - w_phy) * vz_model``, keeps
vx/vy unchanged, and writes a new submission plus provenance metadata.  The
physical vz uses only the range meter and visible attitude columns, so it is
valid on the masked test set.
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

from src.data.io import load_sequence, list_npz_files
from src.features.window_features import _smooth_altitude_vz
from src.validation.submission import (
    expected_submission_lengths,
    load_submission,
    validate_submission,
)

SOURCE_FILES = (
    "scripts/blend_physical_vz.py",
    "src/data/io.py",
    "src/features/window_features.py",
)


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def blend_submission(
    submission: dict,
    test_dir: Path,
    weight_phy: float = 0.5,
    smooth_window: int = 51,
) -> tuple[dict, dict]:
    """Return ``(blended_submission, per_sequence_meta)``.

    ``test_dir`` may point at the test split or any split whose sequences carry
    a range meter and visible attitude columns.  ``weight_phy`` is the fraction
    assigned to the physical vz; ``smooth_window`` is the Savitzky-Golay window
    applied to the attitude-corrected altitude before differentiation.
    """
    if not np.isfinite(weight_phy) or not 0.0 <= weight_phy <= 1.0:
        raise ValueError(f"weight_phy must be finite and within [0, 1]")
    if smooth_window < 3 or smooth_window % 2 == 0:
        raise ValueError("smooth_window must be an odd integer >= 3")

    expected_lengths = expected_submission_lengths(test_dir)
    validated_lengths = validate_submission(submission, expected_lengths)

    blended: dict[str, dict[str, list[float]]] = {}
    per_sequence_meta: dict[str, dict] = {}
    for sequence_id in sorted(expected_lengths, key=lambda s: (len(s), s)):
        seq = load_sequence(test_dir / f"{int(sequence_id):04d}.npz")
        vz_physical = _smooth_altitude_vz(seq, window=smooth_window)
        n = int(validated_lengths[sequence_id])
        if vz_physical.shape != (n,):
            raise ValueError(
                f"physical vz length {vz_physical.shape[0]} != submission {n} "
                f"for sequence {sequence_id}"
            )
        if not np.all(np.isfinite(vz_physical)):
            raise ValueError(f"physical vz contains non-finite values for sequence {sequence_id}")
        model_vz = np.asarray(submission[sequence_id]["vz"], dtype=np.float64)
        fused_vz = weight_phy * vz_physical + (1.0 - weight_phy) * model_vz
        blended[sequence_id] = {
            "vx": list(submission[sequence_id]["vx"]),
            "vy": list(submission[sequence_id]["vy"]),
            "vz": fused_vz.astype(float).tolist(),
        }
        per_sequence_meta[sequence_id] = {
            "n_timestamps": n,
            "vz_physical_min": float(vz_physical.min()),
            "vz_physical_max": float(vz_physical.max()),
            "vz_model_min": float(model_vz.min()),
            "vz_model_max": float(model_vz.max()),
            "vz_fused_mean_abs": float(np.abs(fused_vz).mean()),
        }

    validate_submission(blended, expected_lengths)
    return blended, per_sequence_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub-json", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", type=str, default="test", choices=("test", "train"))
    parser.add_argument("--weight-phy", type=float, default=0.5)
    parser.add_argument("--smooth-window", type=int, default=51)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()

    split_dir = args.dataset_root / args.split
    submission = load_submission(args.sub_json)
    start = perf_counter()
    blended, per_sequence_meta = blend_submission(
        submission,
        split_dir,
        weight_phy=args.weight_phy,
        smooth_window=args.smooth_window,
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
        "method": "physical_vz_range_derivative_blend",
        "input_submission": str(args.sub_json),
        "dataset_root": str(args.dataset_root.resolve()),
        "split": args.split,
        "weight_phy": args.weight_phy,
        "smooth_window": args.smooth_window,
        "blend_formula": "vz = w_phy * vz_physical + (1 - w_phy) * vz_model",
        "provenance_note": (
            "physical vz uses only range meter and visible attitude; "
            "valid on masked test columns"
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
