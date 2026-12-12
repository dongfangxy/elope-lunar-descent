"""Validate submission candidates and record temporal/difference diagnostics."""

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

from src.validation.submission import (
    VELOCITY_KEYS,
    expected_submission_lengths,
    load_submission,
    validate_submission,
)


SOURCE_FILES = (
    "scripts/audit_submission_candidates.py",
    "src/validation/submission.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: _sha256(ROOT / relative_path)
        for relative_path in SOURCE_FILES
    }


def _stack_submission(submission: dict) -> tuple[np.ndarray, np.ndarray]:
    values = []
    groups = []
    for group_index, sequence_id in enumerate(sorted(submission, key=int)):
        sequence_values = np.column_stack(
            [
                np.asarray(submission[sequence_id][axis], dtype=np.float64)
                for axis in VELOCITY_KEYS
            ]
        )
        values.append(sequence_values)
        groups.append(
            np.full(sequence_values.shape[0], group_index, dtype=np.int64)
        )
    return np.vstack(values), np.concatenate(groups)


def candidate_diagnostics(submission: dict) -> dict:
    lengths = validate_submission(submission)
    values, groups = _stack_submission(submission)
    jumps = np.concatenate(
        [
            np.linalg.norm(np.diff(values[groups == group], axis=0), axis=1)
            for group in np.unique(groups)
        ]
    )
    return {
        "sequence_count": len(lengths),
        "timestamp_count": int(sum(lengths.values())),
        "velocity_min": {
            axis: float(values[:, axis_index].min())
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        },
        "velocity_max": {
            axis: float(values[:, axis_index].max())
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        },
        "jump_p95": float(np.quantile(jumps, 0.95)),
        "jump_p99": float(np.quantile(jumps, 0.99)),
        "jump_max": float(jumps.max()),
    }


def difference_diagnostics(reference: dict, candidate: dict) -> dict:
    reference_values, reference_groups = _stack_submission(reference)
    candidate_values, candidate_groups = _stack_submission(candidate)
    if not np.array_equal(reference_groups, candidate_groups):
        raise ValueError("submission group layouts differ")
    if reference_values.shape != candidate_values.shape:
        raise ValueError("submission value shapes differ")
    difference = candidate_values - reference_values
    return {
        "rmse_all_values": float(np.sqrt(np.mean(difference**2))),
        "max_absolute_difference": float(np.max(np.abs(difference))),
        "axis_rmse": {
            axis: float(np.sqrt(np.mean(difference[:, axis_index] ** 2)))
            for axis_index, axis in enumerate(VELOCITY_KEYS)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-json", type=Path, required=True)
    parser.add_argument("--candidate-json", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    expected_lengths = expected_submission_lengths(args.dataset_root / args.split)
    reference = load_submission(args.reference_json)
    validate_submission(reference, expected_lengths=expected_lengths)

    candidates = []
    for path in args.candidate_json:
        submission = load_submission(path)
        validate_submission(submission, expected_lengths=expected_lengths)
        candidates.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "diagnostics": candidate_diagnostics(submission),
                "difference_vs_reference": difference_diagnostics(
                    reference, submission
                ),
            }
        )

    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference": {
            "path": str(args.reference_json),
            "sha256": _sha256(args.reference_json),
            "diagnostics": candidate_diagnostics(reference),
        },
        "candidates": candidates,
        "validation": {
            "dataset_root": str(args.dataset_root.resolve()),
            "split": args.split,
            "expected_sequence_count": len(expected_lengths),
            "expected_timestamp_count": int(sum(expected_lengths.values())),
        },
        "runtime": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "numpy": np.__version__,
        },
        "source_sha256": _source_sha256(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved={args.output_json}")


if __name__ == "__main__":
    main()
