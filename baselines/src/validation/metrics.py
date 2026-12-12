from __future__ import annotations

import numpy as np


def _validate_velocity_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)

    if y_true_arr.ndim != 2 or y_true_arr.shape[1] != 3:
        raise ValueError(f"y_true must have shape (N, 3), got {y_true_arr.shape}")
    if y_pred_arr.shape != y_true_arr.shape:
        raise ValueError(
            f"y_pred must have shape {y_true_arr.shape}, got {y_pred_arr.shape}"
        )
    if y_true_arr.shape[0] == 0:
        raise ValueError("velocity arrays must not be empty")
    if not np.all(np.isfinite(y_true_arr)):
        raise ValueError("y_true contains non-finite values")
    if not np.all(np.isfinite(y_pred_arr)):
        raise ValueError("y_pred contains non-finite values")

    return y_true_arr, y_pred_arr


def _validate_altitude(altitude: np.ndarray, n_samples: int) -> np.ndarray:
    altitude_arr = np.asarray(altitude, dtype=np.float64)
    if altitude_arr.ndim != 1 or altitude_arr.shape[0] != n_samples:
        raise ValueError(
            f"altitude must have shape ({n_samples},), got {altitude_arr.shape}"
        )
    if not np.all(np.isfinite(altitude_arr)):
        raise ValueError("altitude contains non-finite values")

    altitude_abs = np.abs(altitude_arr)
    if np.any(altitude_abs <= 0.0):
        raise ValueError("absolute altitude must be greater than zero")
    return altitude_abs


def _validate_groups(groups: np.ndarray, n_samples: int) -> np.ndarray:
    groups_arr = np.asarray(groups)
    if groups_arr.ndim != 1 or groups_arr.shape[0] != n_samples:
        raise ValueError(f"groups must have shape ({n_samples},), got {groups_arr.shape}")
    if groups_arr.size == 0:
        raise ValueError("groups must not be empty")
    if np.issubdtype(groups_arr.dtype, np.number) and not np.all(
        np.isfinite(groups_arr)
    ):
        raise ValueError("groups contains non-finite values")
    if groups_arr.dtype.kind in {"O", "U", "S"} and any(
        group is None or str(group) == "" for group in groups_arr
    ):
        raise ValueError("groups contains missing or empty values")
    return groups_arr


def velocity_vector_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the global RMSE of the three-dimensional velocity error norm."""
    y_true_arr, y_pred_arr = _validate_velocity_arrays(y_true, y_pred)
    squared_norm = np.sum((y_pred_arr - y_true_arr) ** 2, axis=1)
    return float(np.sqrt(np.mean(squared_norm)))


def sequence_normalized_velocity_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    altitude: np.ndarray,
) -> float:
    """Return the official-style normalized error for one sequence."""
    y_true_arr, y_pred_arr = _validate_velocity_arrays(y_true, y_pred)
    altitude_abs = _validate_altitude(altitude, y_true_arr.shape[0])
    point_error = np.linalg.norm(y_pred_arr - y_true_arr, axis=1)
    return float(np.mean(point_error / altitude_abs))


def normalized_velocity_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
) -> float:
    """Average normalized velocity error per sequence with equal sequence weight."""
    y_true_arr, y_pred_arr = _validate_velocity_arrays(y_true, y_pred)
    altitude_abs = _validate_altitude(altitude, y_true_arr.shape[0])
    groups_arr = _validate_groups(groups, y_true_arr.shape[0])

    sequence_scores = []
    for group in np.unique(groups_arr):
        mask = groups_arr == group
        point_error = np.linalg.norm(y_pred_arr[mask] - y_true_arr[mask], axis=1)
        sequence_scores.append(float(np.mean(point_error / altitude_abs[mask])))

    if not sequence_scores:
        raise ValueError("groups must contain at least one sequence")
    return float(np.mean(sequence_scores))
