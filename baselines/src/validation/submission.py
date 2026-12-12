from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

VELOCITY_KEYS = ("vx", "vy", "vz")


def expected_submission_lengths(test_dir: str | Path) -> dict[str, int]:
    """Read only timestamp arrays and return the expected row count per test sequence."""
    test_dir = Path(test_dir)
    paths = sorted(test_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No test NPZ files found in {test_dir}")

    expected: dict[str, int] = {}
    for path in paths:
        try:
            sequence_id = str(int(path.stem))
        except ValueError as exc:
            raise ValueError(f"Test sequence filename must be numeric: {path.name}") from exc
        if sequence_id in expected:
            raise ValueError(f"Duplicate canonical test sequence id: {sequence_id}")

        with np.load(path, allow_pickle=False) as data:
            timestamps = np.asarray(data["timestamps"], dtype=np.float64)
        if timestamps.ndim != 1 or timestamps.size == 0:
            raise ValueError(
                f"{path.name} timestamps must be a non-empty 1D array, "
                f"got {timestamps.shape}"
            )
        if not np.all(np.isfinite(timestamps)):
            raise ValueError(f"{path.name} timestamps contain non-finite values")
        expected[sequence_id] = int(timestamps.shape[0])
    return expected


def load_submission(path: str | Path) -> dict:
    path = Path(path)
    try:
        submission = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON submission {path}: {exc}") from exc
    if not isinstance(submission, dict):
        raise ValueError(f"Submission top level must be an object: {path}")
    return submission


def validate_submission(
    submission: dict,
    expected_lengths: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Validate submission structure and return the row count for each sequence."""
    if not isinstance(submission, dict) or not submission:
        raise ValueError("submission must be a non-empty object")
    if any(not isinstance(sequence_id, str) or not sequence_id for sequence_id in submission):
        raise ValueError("submission sequence ids must be non-empty strings")

    expected = dict(expected_lengths) if expected_lengths is not None else None
    if expected is not None:
        actual_ids = set(submission)
        expected_ids = set(expected)
        if actual_ids != expected_ids:
            missing = sorted(expected_ids - actual_ids)
            extra = sorted(actual_ids - expected_ids)
            raise ValueError(
                f"submission sequence ids mismatch: missing={missing}, extra={extra}"
            )

    lengths: dict[str, int] = {}
    for sequence_id, row in submission.items():
        if not isinstance(row, dict):
            raise ValueError(f"{sequence_id} row must be an object")
        if set(row) != set(VELOCITY_KEYS):
            raise ValueError(
                f"{sequence_id} keys must be exactly {list(VELOCITY_KEYS)}, "
                f"got {sorted(row)}"
            )

        axis_lengths = []
        for axis in VELOCITY_KEYS:
            try:
                values = np.asarray(row[axis], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{sequence_id}.{axis} must be numeric") from exc
            if values.ndim != 1 or values.size == 0:
                raise ValueError(
                    f"{sequence_id}.{axis} must be a non-empty 1D array, "
                    f"got {values.shape}"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{sequence_id}.{axis} contains non-finite values")
            axis_lengths.append(int(values.shape[0]))

        if len(set(axis_lengths)) != 1:
            raise ValueError(
                f"{sequence_id} velocity axis lengths differ: {axis_lengths}"
            )
        length = axis_lengths[0]
        if expected is not None:
            expected_length = expected[sequence_id]
            if length != expected_length:
                raise ValueError(
                    f"{sequence_id} timestamp count mismatch: "
                    f"submission={length}, expected={expected_length}"
                )
        lengths[sequence_id] = length
    return lengths


def _sequence_sort_key(sequence_id: str) -> tuple[int, int | str]:
    try:
        return 0, int(sequence_id)
    except ValueError:
        return 1, sequence_id


def blend_submissions(
    submission_a: dict,
    submission_b: dict,
    weight_a: float,
) -> dict[str, dict[str, list[float]]]:
    """Blend two structurally compatible submissions with a convex weight."""
    if not np.isfinite(weight_a) or not 0.0 <= weight_a <= 1.0:
        raise ValueError(f"weight_a must be finite and within [0, 1], got {weight_a}")

    lengths_a = validate_submission(submission_a)
    lengths_b = validate_submission(submission_b)
    if set(lengths_a) != set(lengths_b):
        missing_in_b = sorted(set(lengths_a) - set(lengths_b))
        extra_in_b = sorted(set(lengths_b) - set(lengths_a))
        raise ValueError(
            "submission sequence ids mismatch: "
            f"missing_in_b={missing_in_b}, extra_in_b={extra_in_b}"
        )
    for sequence_id in lengths_a:
        if lengths_a[sequence_id] != lengths_b[sequence_id]:
            raise ValueError(
                f"{sequence_id} submission lengths mismatch: "
                f"a={lengths_a[sequence_id]}, b={lengths_b[sequence_id]}"
            )

    weight_b = 1.0 - weight_a
    merged: dict[str, dict[str, list[float]]] = {}
    for sequence_id in sorted(lengths_a, key=_sequence_sort_key):
        merged[sequence_id] = {}
        for axis in VELOCITY_KEYS:
            values_a = np.asarray(submission_a[sequence_id][axis], dtype=np.float64)
            values_b = np.asarray(submission_b[sequence_id][axis], dtype=np.float64)
            merged[sequence_id][axis] = (
                weight_a * values_a + weight_b * values_b
            ).astype(float).tolist()

    validate_submission(merged, expected_lengths=lengths_a)
    return merged
