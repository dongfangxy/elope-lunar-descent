"""Apply sequence-isolated Savitzky-Golay smoothing to a submission.

This post-processor is intentionally independent of model training and physics
fusion. It validates the input, smooths all three velocity axes within each
sequence, validates the output against dataset timestamps, and records full
provenance without modifying the input submission.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path
import platform
import sys

import numpy as np
from scipy.ndimage import median_filter


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.smoothing import smooth_velocity_sequences
from src.validation.submission import (
    VELOCITY_KEYS,
    expected_submission_lengths,
    load_submission,
    validate_submission,
)


SOURCE_FILES = (
    "scripts/post_smooth_submission.py",
    "src/models/smoothing.py",
    "src/validation/submission.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: _sha256(ROOT / relative_path)
        for relative_path in SOURCE_FILES
    }


def _validated_window(window: int, name: str = "window") -> int:
    if not isinstance(window, Integral) or isinstance(window, bool):
        raise ValueError(f"{name} must be an odd integer >= 1")
    value = int(window)
    if value < 1 or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer >= 1")
    return value


def _sequence_sort_key(sequence_id: str) -> tuple[int, int | str]:
    try:
        return 0, int(sequence_id)
    except ValueError:
        return 1, sequence_id


def _jump_diagnostics(values: np.ndarray) -> dict[str, float]:
    jumps = np.linalg.norm(np.diff(values, axis=0), axis=1)
    if jumps.size == 0:
        return {"jump_p99": 0.0, "jump_max": 0.0}
    return {
        "jump_p99": float(np.quantile(jumps, 0.99)),
        "jump_max": float(jumps.max()),
    }


def post_smooth_submission(
    submission: dict,
    window: int,
    median_window: int = 1,
    expected_lengths: dict[str, int] | None = None,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict]]:
    """Return a new smoothed submission and per-sequence diagnostics."""
    window = _validated_window(window, "window")
    if window < 3:
        raise ValueError("window must be an odd integer >= 3")
    median_window = _validated_window(median_window, "median_window")
    lengths = validate_submission(submission, expected_lengths=expected_lengths)
    ordered_ids = sorted(lengths, key=_sequence_sort_key)

    rows = []
    groups = []
    for group_index, sequence_id in enumerate(ordered_ids):
        values = np.column_stack(
            [
                np.asarray(submission[sequence_id][axis], dtype=np.float64)
                for axis in VELOCITY_KEYS
            ]
        )
        rows.append(values)
        groups.append(np.full(values.shape[0], group_index, dtype=np.int64))

    stacked = np.vstack(rows)
    group_array = np.concatenate(groups)
    robust = stacked.copy()
    if median_window > 1:
        for group_index in np.unique(group_array):
            mask = group_array == group_index
            robust[mask] = median_filter(
                stacked[mask], size=(median_window, 1), mode="nearest"
            )
    smoothed = smooth_velocity_sequences(robust, group_array, window=window)

    result: dict[str, dict[str, list[float]]] = {}
    diagnostics: dict[str, dict] = {}
    offset = 0
    for sequence_id, original in zip(ordered_ids, rows, strict=True):
        count = original.shape[0]
        output = smoothed[offset : offset + count]
        offset += count
        result[sequence_id] = {
            axis: output[:, axis_index].astype(float).tolist()
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        }
        diagnostics[sequence_id] = {
            "n_timestamps": count,
            "input": _jump_diagnostics(original),
            "output": _jump_diagnostics(output),
            "max_absolute_shift": {
                axis: float(np.max(np.abs(output[:, axis_index] - original[:, axis_index])))
                for axis_index, axis in enumerate(VELOCITY_KEYS)
            },
            "median_filter_max_absolute_shift": {
                axis: float(np.max(np.abs(robust[offset - count : offset, axis_index] - original[:, axis_index])))
                for axis_index, axis in enumerate(VELOCITY_KEYS)
            },
        }

    validate_submission(result, expected_lengths=lengths)
    return result, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--median-window", type=int, default=1)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()

    expected_lengths = expected_submission_lengths(args.dataset_root / args.split)
    submission = load_submission(args.input_json)
    smoothed, diagnostics = post_smooth_submission(
        submission,
        window=args.window,
        median_window=args.median_window,
        expected_lengths=expected_lengths,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(smoothed, ensure_ascii=False), encoding="utf-8"
    )
    output_sha256 = _sha256(args.output_json)

    metadata_path = args.metadata_json or args.output_json.with_suffix(".meta.json")
    metadata = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "sequence_isolated_median_then_savgol_post_smoothing",
        "input_submission": str(args.input_json),
        "input_sha256": _sha256(args.input_json),
        "output_submission": str(args.output_json),
        "output_sha256": output_sha256,
        "dataset_root": str(args.dataset_root.resolve()),
        "split": args.split,
        "window": _validated_window(args.window, "window"),
        "median_window": _validated_window(args.median_window, "median_window"),
        "polyorder": 2,
        "mode": "interp",
        "axes": list(VELOCITY_KEYS),
        "sequence_count": len(smoothed),
        "timestamp_count": int(sum(expected_lengths.values())),
        "per_sequence": diagnostics,
        "runtime": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "numpy": np.__version__,
        },
        "source_sha256": _source_sha256(),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"saved={args.output_json}")
    print(f"sha256={output_sha256}")
    print(f"metadata={metadata_path}")


if __name__ == "__main__":
    main()
