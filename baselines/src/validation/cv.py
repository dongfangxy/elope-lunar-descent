from __future__ import annotations

from numbers import Integral

import numpy as np
from sklearn.model_selection import GroupKFold

from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig
from src.validation.metrics import normalized_velocity_score, velocity_vector_rmse


def _validated_cv_inputs(
    x: np.ndarray,
    y: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    if not isinstance(n_splits, Integral) or isinstance(n_splits, bool):
        raise ValueError('n_splits must be an integer')
    n_splits_int = int(n_splits)
    if n_splits_int < 2:
        raise ValueError('n_splits must be at least 2')

    try:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        altitude_arr = np.asarray(altitude, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError('x, y, and altitude must be numeric arrays') from exc
    groups_arr = np.asarray(groups)

    if x_arr.ndim != 2:
        raise ValueError(f'x must be 2D, got shape {x_arr.shape}')
    if y_arr.ndim != 2 or y_arr.shape[1] != 3:
        raise ValueError(f'y must have shape (n_samples, 3), got {y_arr.shape}')
    if altitude_arr.ndim != 1:
        raise ValueError(f'altitude must be 1D, got shape {altitude_arr.shape}')
    if groups_arr.ndim != 1:
        raise ValueError(f'groups must be 1D, got shape {groups_arr.shape}')

    n_samples = x_arr.shape[0]
    if n_samples == 0:
        raise ValueError('CV input must contain at least one sample')
    if x_arr.shape[1] == 0:
        raise ValueError('x must contain at least one feature')
    if y_arr.shape[0] != n_samples:
        raise ValueError('x and y sample counts differ')
    if altitude_arr.shape[0] != n_samples:
        raise ValueError('altitude length must equal the sample count')
    if groups_arr.shape[0] != n_samples:
        raise ValueError('groups length must equal the sample count')

    if not np.all(np.isfinite(x_arr)):
        raise ValueError('x contains non-finite values')
    if not np.all(np.isfinite(y_arr)):
        raise ValueError('y contains non-finite values')
    if not np.all(np.isfinite(altitude_arr)):
        raise ValueError('altitude contains non-finite values')
    if np.issubdtype(groups_arr.dtype, np.number) and not np.all(
        np.isfinite(groups_arr)
    ):
        raise ValueError('groups contains non-finite values')

    unique_groups = np.unique(groups_arr)
    if unique_groups.size < n_splits_int:
        raise ValueError(
            'n_splits cannot exceed the number of unique groups: '
            f'{n_splits_int} > {unique_groups.size}'
        )

    return x_arr, y_arr, altitude_arr, groups_arr, n_splits_int


def _altitude_weights(
    altitude: np.ndarray, weight_exponent: float = 0.0
) -> np.ndarray | None:
    """Return per-sample weights ``altitude**-weight_exponent`` (metric-aligned).

    With ``weight_exponent=1.0`` samples are weighted by ``1/altitude``, matching
    the official normalized metric which divides velocity error by altitude.
    ``0.0`` disables weighting (uniform weights).
    """
    if not np.isfinite(weight_exponent) or weight_exponent < 0.0:
        raise ValueError(
            f"weight_exponent must be finite and non-negative, got {weight_exponent}"
        )
    if weight_exponent == 0.0:
        return None
    altitude_abs = np.abs(np.asarray(altitude, dtype=np.float64))
    weights = altitude_abs ** (-weight_exponent)
    if not np.all(np.isfinite(weights)):
        raise ValueError("altitude weighting produced non-finite weights")
    return weights


def group_cv_eval(
    x: np.ndarray,
    y: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    cfg: BaselineRegressorConfig | None = None,
    return_oof: bool = False,
    weight_exponent: float = 0.0,
) -> dict:
    x_arr, y_arr, altitude_arr, groups_arr, n_splits_int = _validated_cv_inputs(
        x,
        y,
        altitude,
        groups,
        n_splits,
    )
    gkf = GroupKFold(n_splits=n_splits_int)
    oof_pred = np.full_like(y_arr, fill_value=np.nan, dtype=np.float64)
    fold_scores: list[float] = []
    fold_vector_rmse: list[float] = []
    fold_details: list[dict] = []

    sample_weight = _altitude_weights(altitude_arr, weight_exponent)

    for fold, (train_idx, valid_idx) in enumerate(
        gkf.split(x_arr, y_arr, groups=groups_arr), start=1
    ):
        model = BaselineRegressor(cfg)
        if sample_weight is not None:
            model.fit(
                x_arr[train_idx],
                y_arr[train_idx],
                sample_weight=sample_weight[train_idx],
            )
        else:
            model.fit(x_arr[train_idx], y_arr[train_idx])
        pred = model.predict(x_arr[valid_idx])
        if pred.shape != y_arr[valid_idx].shape:
            raise RuntimeError(
                'Model prediction shape mismatch: '
                f'expected {y_arr[valid_idx].shape}, got {pred.shape}'
            )
        if not np.all(np.isfinite(pred)):
            raise RuntimeError('Model predictions contain non-finite values')
        oof_pred[valid_idx] = pred

        normalized_score = normalized_velocity_score(
            y_arr[valid_idx],
            pred,
            altitude_arr[valid_idx],
            groups_arr[valid_idx],
        )
        vector_rmse = velocity_vector_rmse(y_arr[valid_idx], pred)
        fold_scores.append(normalized_score)
        fold_vector_rmse.append(vector_rmse)
        fold_details.append(
            {
                'fold': fold,
                'train_sequence_ids': np.unique(groups_arr[train_idx]).tolist(),
                'valid_sequence_ids': np.unique(groups_arr[valid_idx]).tolist(),
                'normalized_score': normalized_score,
                'vector_rmse': vector_rmse,
            }
        )

    if not np.all(np.isfinite(oof_pred)):
        raise RuntimeError('OOF predictions are incomplete or contain non-finite values')

    result = {
        'metric_name': 'normalized_velocity_error',
        'weight_exponent': weight_exponent,
        'fold_scores': fold_scores,
        'mean_score': normalized_velocity_score(
            y_arr,
            oof_pred,
            altitude_arr,
            groups_arr,
        ),
        'fold_vector_rmse': fold_vector_rmse,
        'mean_vector_rmse': velocity_vector_rmse(y_arr, oof_pred),
        'fold_details': fold_details,
    }
    if return_oof:
        result['oof_pred'] = oof_pred
    return result
