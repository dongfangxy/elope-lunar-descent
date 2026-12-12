from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nested_adaptive_selection import (  # noqa: E402
    _build_feature_variants,
    _load_cache,
)
from src.models.smoothing import smooth_velocity_sequences  # noqa: E402
from src.validation.metrics import (  # noqa: E402
    normalized_velocity_score,
    velocity_vector_rmse,
)


LIGHTGBM_CONFIGS = (
    {
        'name': 'l2_leaf15_child20',
        'objective': 'regression_l2',
        'num_leaves': 15,
        'min_child_samples': 20,
    },
    {
        'name': 'l2_leaf31_child40',
        'objective': 'regression_l2',
        'num_leaves': 31,
        'min_child_samples': 40,
    },
    {
        'name': 'l2_leaf31_child20',
        'objective': 'regression_l2',
        'num_leaves': 31,
        'min_child_samples': 20,
    },
)
CONFIG_BY_NAME = {config['name']: config for config in LIGHTGBM_CONFIGS}
VARIANT_NAMES = (
    'motion_timesurface_71',
    'landscape_only_80',
    'confidence_100',
)
SOURCE_FILES = (
    'scripts/nested_lightgbm_selection.py',
    'scripts/nested_adaptive_selection.py',
    'src/features/window_features.py',
    'src/models/smoothing.py',
    'src/validation/metrics.py',
)

warnings.filterwarnings(
    'ignore',
    message='X does not have valid feature names, but LGBMRegressor was fitted',
    category=UserWarning,
)


def _parse_names(value: str, allowed: tuple[str, ...], label: str) -> list[str]:
    names = [item.strip() for item in value.split(',') if item.strip()]
    unknown = [name for name in names if name not in allowed]
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f'{label} must be selected from {allowed}, got unknown values {unknown}'
        )
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f'{label} must not contain duplicates')
    return names


def _parse_variants(value: str) -> list[str]:
    return _parse_names(value, VARIANT_NAMES, 'variants')


def _parse_configs(value: str) -> list[str]:
    return _parse_names(value, tuple(CONFIG_BY_NAME), 'configs')


def _parse_windows(value: str) -> list[int]:
    try:
        windows = [int(item.strip()) for item in value.split(',') if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('smooth windows must be integers') from exc
    if not windows or any(window < 0 for window in windows):
        raise argparse.ArgumentTypeError(
            'smooth windows must be non-negative integers'
        )
    if len(set(windows)) != len(windows):
        raise argparse.ArgumentTypeError('smooth windows must not contain duplicates')
    return windows


def _parse_weight_exponents(value: str) -> list[float]:
    try:
        exponents = [float(item.strip()) for item in value.split(',') if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            'weight exponents must be numeric'
        ) from exc
    if not exponents or any(
        not np.isfinite(exponent) or exponent < 0.0 for exponent in exponents
    ):
        raise argparse.ArgumentTypeError(
            'weight exponents must be finite and non-negative'
        )
    if len(set(exponents)) != len(exponents):
        raise argparse.ArgumentTypeError(
            'weight exponents must not contain duplicates'
        )
    return exponents


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: _sha256(ROOT / relative_path)
        for relative_path in SOURCE_FILES
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(path)


def _atomic_write_npz(
    path: Path,
    y: np.ndarray,
    oof: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp.npz')
    np.savez_compressed(
        temporary,
        y_true=y,
        y_pred=oof,
        altitude=altitude,
        groups=groups,
    )
    temporary.replace(path)


def _build_model(
    config: dict,
    n_estimators: int,
    learning_rate: float,
    random_state: int,
) -> MultiOutputRegressor:
    base = LGBMRegressor(
        objective=config['objective'],
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=config['num_leaves'],
        min_child_samples=config['min_child_samples'],
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    return MultiOutputRegressor(base, n_jobs=1)


def _fit_predict(
    train_features: np.ndarray,
    train_y: np.ndarray,
    train_altitude: np.ndarray,
    valid_features: np.ndarray,
    config: dict,
    n_estimators: int,
    learning_rate: float,
    random_state: int,
    weight_exponent: float,
) -> np.ndarray:
    sample_weight = np.abs(train_altitude) ** (-weight_exponent)
    sample_weight /= sample_weight.mean()
    model = _build_model(
        config, n_estimators, learning_rate, random_state
    )
    model.fit(train_features, train_y, sample_weight=sample_weight)
    return np.asarray(model.predict(valid_features), dtype=np.float64)


def _inner_oof(
    features: np.ndarray,
    y: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    config: dict,
    n_splits: int,
    n_estimators: int,
    learning_rate: float,
    random_state: int,
    weight_exponent: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    oof = np.full_like(y, np.nan, dtype=np.float64)
    fold_indices = []
    splitter = GroupKFold(n_splits=n_splits)
    for train_index, valid_index in splitter.split(features, y, groups=groups):
        fold_indices.append(valid_index)
        oof[valid_index] = _fit_predict(
            features[train_index],
            y[train_index],
            altitude[train_index],
            features[valid_index],
            config,
            n_estimators,
            learning_rate,
            random_state,
            weight_exponent,
        )
    if not np.isfinite(oof).all():
        raise RuntimeError('inner OOF predictions are incomplete')
    return oof, fold_indices


def _build_payload(
    args: argparse.Namespace,
    cache_metadata: dict,
    cache_sha256: str,
    y: np.ndarray,
    oof: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
    outer_details: list[dict],
    total_start: float,
    complete: bool,
) -> dict:
    completed_mask = np.isfinite(oof).all(axis=1)
    payload = {
        'schema_version': 1,
        'status': 'complete' if complete else 'running',
        'updated_at_utc': datetime.now(timezone.utc).isoformat(),
        'sample_count': int(y.shape[0]),
        'sequence_count': int(np.unique(groups).size),
        'completed_outer_folds': len(outer_details),
        'cache': {
            'path': str(args.cache),
            'sha256': cache_sha256,
            'metadata': cache_metadata,
        },
        'selection_space': {
            'variants': args.variants,
            'configs': args.configs,
            'smooth_windows': args.smooth_windows,
            'outer_splits': args.outer_splits,
            'inner_splits': args.inner_splits,
            'n_estimators': args.n_estimators,
            'learning_rate': args.learning_rate,
            'weight_exponents': args.weight_exponents,
            'random_state': args.random_state,
            'n_jobs': 1,
        },
        'runtime': {
            'python': sys.version,
            'executable': sys.executable,
            'numpy': version('numpy'),
            'scikit_learn': version('scikit-learn'),
            'lightgbm': version('lightgbm'),
        },
        'source_sha256': _source_sha256(),
        'seconds_total': perf_counter() - total_start,
        'outer_details': outer_details,
    }
    if np.any(completed_mask):
        payload['partial_nested_oof_score'] = normalized_velocity_score(
            y[completed_mask],
            oof[completed_mask],
            altitude[completed_mask],
            groups[completed_mask],
        )
    if complete:
        payload['nested_oof_score'] = normalized_velocity_score(
            y, oof, altitude, groups
        )
        payload['nested_vector_rmse'] = velocity_vector_rmse(y, oof)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument(
        '--variants',
        type=_parse_variants,
        default=list(VARIANT_NAMES),
    )
    parser.add_argument(
        '--configs',
        type=_parse_configs,
        default=list(CONFIG_BY_NAME),
    )
    parser.add_argument(
        '--smooth-windows',
        type=_parse_windows,
        default=[43, 71],
    )
    parser.add_argument('--outer-splits', type=int, default=5)
    parser.add_argument('--inner-splits', type=int, default=4)
    parser.add_argument('--n-estimators', type=int, default=500)
    parser.add_argument('--learning-rate', type=float, default=0.03)
    parser.add_argument('--weight-exp', type=float, default=3.0)
    parser.add_argument('--weight-exps', type=_parse_weight_exponents)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-npz', type=Path, required=True)
    args = parser.parse_args()

    if args.outer_splits < 2 or args.inner_splits < 2:
        raise ValueError('outer_splits and inner_splits must be at least 2')
    if args.n_estimators < 1:
        raise ValueError('n_estimators must be positive')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise ValueError('learning_rate must be finite and positive')
    if not np.isfinite(args.weight_exp) or args.weight_exp < 0.0:
        raise ValueError('weight_exp must be finite and non-negative')
    args.weight_exponents = (
        args.weight_exps if args.weight_exps is not None else [args.weight_exp]
    )

    x, y, altitude, groups, cache_metadata = _load_cache(args.cache)
    unique_groups = np.unique(groups)
    if args.outer_splits > unique_groups.size:
        raise ValueError('outer_splits must not exceed the sequence count')
    features_by_variant = _build_feature_variants(x)
    cache_sha256 = _sha256(args.cache)
    outer_oof = np.full_like(y, np.nan, dtype=np.float64)
    outer_details = []
    total_start = perf_counter()
    outer_splitter = GroupKFold(n_splits=args.outer_splits)

    for outer_fold, (train_index, valid_index) in enumerate(
        outer_splitter.split(x, y, groups=groups), start=1
    ):
        fold_start = perf_counter()
        train_groups = groups[train_index]
        if args.inner_splits > np.unique(train_groups).size:
            raise ValueError(
                'inner_splits must not exceed an outer-training group count'
            )
        candidate_rows = []

        for variant_name in args.variants:
            features = features_by_variant[variant_name]
            for config_name in args.configs:
                config = CONFIG_BY_NAME[config_name]
                for weight_exponent in args.weight_exponents:
                    inner_prediction, inner_fold_indices = _inner_oof(
                        features[train_index],
                        y[train_index],
                        altitude[train_index],
                        train_groups,
                        config,
                        args.inner_splits,
                        args.n_estimators,
                        args.learning_rate,
                        args.random_state,
                        weight_exponent,
                    )
                    for smooth_window in args.smooth_windows:
                        smoothed = smooth_velocity_sequences(
                            inner_prediction, train_groups, smooth_window
                        )
                        candidate_rows.append(
                            {
                                'variant': variant_name,
                                'feature_count': int(features.shape[1]),
                                'config': config,
                                'weight_exponent': weight_exponent,
                                'smooth_window': smooth_window,
                                'score': normalized_velocity_score(
                                    y[train_index],
                                    smoothed,
                                    altitude[train_index],
                                    train_groups,
                                ),
                                'fold_scores': [
                                    normalized_velocity_score(
                                        y[train_index][fold_index],
                                        smoothed[fold_index],
                                        altitude[train_index][fold_index],
                                        train_groups[fold_index],
                                    )
                                    for fold_index in inner_fold_indices
                                ],
                            }
                        )

        selected = min(
            candidate_rows,
            key=lambda row: (
                row['score'],
                args.variants.index(row['variant']),
                args.configs.index(row['config']['name']),
                args.weight_exponents.index(row['weight_exponent']),
                args.smooth_windows.index(row['smooth_window']),
            ),
        )
        selected_features = features_by_variant[selected['variant']]
        outer_prediction = _fit_predict(
            selected_features[train_index],
            y[train_index],
            altitude[train_index],
            selected_features[valid_index],
            selected['config'],
            args.n_estimators,
            args.learning_rate,
            args.random_state,
            selected['weight_exponent'],
        )
        outer_prediction = smooth_velocity_sequences(
            outer_prediction, groups[valid_index], selected['smooth_window']
        )
        outer_oof[valid_index] = outer_prediction
        detail = {
            'outer_fold': outer_fold,
            'train_sequence_ids': np.unique(groups[train_index]).tolist(),
            'valid_sequence_ids': np.unique(groups[valid_index]).tolist(),
            'selected': selected,
            'inner_candidates': sorted(
                candidate_rows,
                key=lambda row: (
                    row['score'],
                    row['variant'],
                    row['config']['name'],
                    row['weight_exponent'],
                    row['smooth_window'],
                ),
            ),
            'outer_score': normalized_velocity_score(
                y[valid_index],
                outer_prediction,
                altitude[valid_index],
                groups[valid_index],
            ),
            'outer_vector_rmse': velocity_vector_rmse(
                y[valid_index], outer_prediction
            ),
            'seconds': perf_counter() - fold_start,
        }
        outer_details.append(detail)
        payload = _build_payload(
            args,
            cache_metadata,
            cache_sha256,
            y,
            outer_oof,
            altitude,
            groups,
            outer_details,
            total_start,
            complete=False,
        )
        _atomic_write_json(args.output_json, payload)
        _atomic_write_npz(
            args.output_npz, y, outer_oof, altitude, groups
        )
        print(
            json.dumps(
                {
                    'outer_fold': outer_fold,
                    'selected': selected,
                    'outer_score': detail['outer_score'],
                    'partial_nested_oof_score': payload[
                        'partial_nested_oof_score'
                    ],
                    'seconds': detail['seconds'],
                }
            ),
            flush=True,
        )

    if not np.isfinite(outer_oof).all():
        raise RuntimeError('nested outer OOF predictions are incomplete')
    payload = _build_payload(
        args,
        cache_metadata,
        cache_sha256,
        y,
        outer_oof,
        altitude,
        groups,
        outer_details,
        total_start,
        complete=True,
    )
    _atomic_write_json(args.output_json, payload)
    _atomic_write_npz(args.output_npz, y, outer_oof, altitude, groups)
    print(json.dumps({'nested_oof_score': payload['nested_oof_score']}))


if __name__ == '__main__':
    main()
