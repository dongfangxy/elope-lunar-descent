from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.baseline_regressor import (  # noqa: E402
    BaselineRegressor,
    BaselineRegressorConfig,
)
from src.features.window_features import build_cmax_confidence_features  # noqa: E402
from src.models.smoothing import smooth_velocity_sequences  # noqa: E402
from src.validation.cv import group_cv_eval  # noqa: E402
from src.validation.metrics import (  # noqa: E402
    normalized_velocity_score,
    velocity_vector_rmse,
)


SOURCE_FILES = (
    'scripts/nested_adaptive_selection.py',
    'src/validation/cv.py',
    'src/validation/metrics.py',
    'src/models/baseline_regressor.py',
    'src/models/smoothing.py',
    'src/features/window_features.py',
    'src/models/motion_field.py',
)


def _columns(*blocks: tuple[int, int]) -> np.ndarray:
    return np.concatenate([np.arange(start, stop) for start, stop in blocks])


BASE_FEATURE_VARIANTS = {
    'motion_timesurface_71': _columns((0, 71)),
    'quality_only_77': _columns((0, 71), (86, 92)),
    'landscape_only_80': _columns((0, 71), (77, 86)),
    'quality_landscape_86': _columns((0, 71), (77, 92)),
    'cmax_velocity_77': _columns((0, 77)),
    'full_92': _columns((0, 92)),
}
FEATURE_VARIANT_NAMES = tuple(BASE_FEATURE_VARIANTS) + (
    'gated_margin_75',
    'confidence_100',
)


def _build_feature_variants(x: np.ndarray) -> dict[str, np.ndarray]:
    confidence = build_cmax_confidence_features(x)
    variants = {
        name: x[:, columns] for name, columns in BASE_FEATURE_VARIANTS.items()
    }
    variants['gated_margin_75'] = np.hstack((confidence[:, :71], confidence[:, 96:100]))
    variants['confidence_100'] = confidence
    return variants


def _parse_variant_names(value: str) -> list[str]:
    names = [item.strip() for item in value.split(',') if item.strip()]
    unknown = [name for name in names if name not in FEATURE_VARIANT_NAMES]
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f'variants must be selected from {FEATURE_VARIANT_NAMES}, got {unknown}'
        )
    return names


def _parse_smooth_windows(value: str) -> list[int]:
    try:
        windows = [int(item.strip()) for item in value.split(',') if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('smooth windows must be integers') from exc
    if not windows or any(window < 0 for window in windows):
        raise argparse.ArgumentTypeError('smooth windows must be non-negative')
    return windows


def _source_sha256() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in SOURCE_FILES
    }


def _load_cache(path: Path) -> tuple[np.ndarray, ...]:
    with np.load(path, allow_pickle=False) as cache:
        x = np.asarray(cache['x'], dtype=np.float64)
        y = np.asarray(cache['y'], dtype=np.float64)
        altitude = np.asarray(cache['altitude'], dtype=np.float64)
        groups = np.asarray(cache['groups'])
        metadata_json = str(np.asarray(cache['metadata_json']).item())
    if x.ndim != 2 or x.shape[1] != 92:
        raise ValueError(f'expected a 92-column adaptive cache, got {x.shape}')
    if y.shape != (x.shape[0], 3):
        raise ValueError(f'y must have shape ({x.shape[0]}, 3), got {y.shape}')
    if altitude.shape != (x.shape[0],) or groups.shape != (x.shape[0],):
        raise ValueError('altitude and groups must have one value per sample')
    if not all(np.isfinite(array).all() for array in (x, y, altitude)):
        raise ValueError('feature cache contains non-finite numeric values')
    return x, y, altitude, groups, json.loads(metadata_json)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument(
        '--variants',
        type=_parse_variant_names,
        default=list(FEATURE_VARIANT_NAMES),
    )
    parser.add_argument(
        '--smooth-windows',
        type=_parse_smooth_windows,
        default=[0, 43, 71],
    )
    parser.add_argument('--outer-splits', type=int, default=5)
    parser.add_argument('--inner-splits', type=int, default=4)
    parser.add_argument('--weight-exp', type=float, default=3.0)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-npz', type=Path, required=True)
    args = parser.parse_args()

    x, y, altitude, groups, cache_metadata = _load_cache(args.cache)
    feature_variants = _build_feature_variants(x)
    unique_groups = np.unique(groups)
    if args.outer_splits < 2 or args.outer_splits > unique_groups.size:
        raise ValueError('outer_splits must be between 2 and the sequence count')
    if args.inner_splits < 2 or args.inner_splits >= unique_groups.size:
        raise ValueError('inner_splits must be between 2 and sequence_count - 1')
    if not np.isfinite(args.weight_exp) or args.weight_exp < 0.0:
        raise ValueError('weight_exp must be finite and non-negative')

    cfg = BaselineRegressorConfig(
        model_type='hist_gradient_boosting',
        random_state=args.random_state,
        n_jobs=1,
        hgb_max_iter=300,
        hgb_learning_rate=0.05,
        hgb_max_leaf_nodes=31,
        hgb_min_samples_leaf=10,
        hgb_l2_regularization=1.0,
    )
    outer_oof = np.full_like(y, np.nan, dtype=np.float64)
    outer_details = []
    total_start = perf_counter()
    outer_splitter = GroupKFold(n_splits=args.outer_splits)

    for outer_fold, (train_index, valid_index) in enumerate(
        outer_splitter.split(x, y, groups=groups), start=1
    ):
        fold_start = perf_counter()
        inner_groups = groups[train_index]
        if np.unique(inner_groups).size < args.inner_splits:
            raise ValueError('inner_splits exceeds outer-training sequence count')
        candidate_rows = []

        for variant_name in args.variants:
            features = feature_variants[variant_name]
            inner_result = group_cv_eval(
                features[train_index],
                y[train_index],
                altitude[train_index],
                inner_groups,
                n_splits=args.inner_splits,
                cfg=cfg,
                return_oof=True,
                weight_exponent=args.weight_exp,
            )
            inner_oof = np.asarray(inner_result.pop('oof_pred'), dtype=np.float64)
            for smooth_window in args.smooth_windows:
                inner_prediction = smooth_velocity_sequences(
                    inner_oof, inner_groups, smooth_window
                )
                candidate_rows.append(
                    {
                        'variant': variant_name,
                        'feature_count': int(features.shape[1]),
                        'smooth_window': smooth_window,
                        'score': normalized_velocity_score(
                            y[train_index],
                            inner_prediction,
                            altitude[train_index],
                            inner_groups,
                        ),
                    }
                )

        selected = min(
            candidate_rows,
            key=lambda row: (
                row['score'],
                args.variants.index(row['variant']),
                args.smooth_windows.index(row['smooth_window']),
            ),
        )
        selected_features = feature_variants[selected['variant']]
        sample_weight = np.abs(altitude[train_index]) ** (-args.weight_exp)
        model = BaselineRegressor(cfg).fit(
            selected_features[train_index],
            y[train_index],
            sample_weight=sample_weight,
        )
        outer_prediction = model.predict(selected_features[valid_index])
        outer_prediction = smooth_velocity_sequences(
            outer_prediction, groups[valid_index], selected['smooth_window']
        )
        outer_oof[valid_index] = outer_prediction
        outer_score = normalized_velocity_score(
            y[valid_index],
            outer_prediction,
            altitude[valid_index],
            groups[valid_index],
        )
        outer_details.append(
            {
                'outer_fold': outer_fold,
                'train_sequence_ids': np.unique(groups[train_index]).tolist(),
                'valid_sequence_ids': np.unique(groups[valid_index]).tolist(),
                'selected': selected,
                'inner_candidates': sorted(
                    candidate_rows,
                    key=lambda row: (row['score'], row['variant'], row['smooth_window']),
                ),
                'outer_score': outer_score,
                'outer_vector_rmse': velocity_vector_rmse(
                    y[valid_index], outer_prediction
                ),
                'seconds': perf_counter() - fold_start,
            }
        )
        print(
            json.dumps(
                {
                    'outer_fold': outer_fold,
                    'selected': selected,
                    'outer_score': outer_score,
                    'seconds': outer_details[-1]['seconds'],
                }
            ),
            flush=True,
        )

    if not np.isfinite(outer_oof).all():
        raise RuntimeError('nested OOF predictions are incomplete')
    payload = {
        'schema_version': 1,
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'nested_oof_score': normalized_velocity_score(
            y, outer_oof, altitude, groups
        ),
        'nested_vector_rmse': velocity_vector_rmse(y, outer_oof),
        'sample_count': int(x.shape[0]),
        'sequence_count': int(unique_groups.size),
        'cache': {
            'path': str(args.cache),
            'sha256': hashlib.sha256(args.cache.read_bytes()).hexdigest(),
            'metadata': cache_metadata,
        },
        'selection_space': {
            'variants': args.variants,
            'smooth_windows': args.smooth_windows,
            'outer_splits': args.outer_splits,
            'inner_splits': args.inner_splits,
            'weight_exponent': args.weight_exp,
        },
        'model': asdict(cfg),
        'source_sha256': _source_sha256(),
        'seconds_total': perf_counter() - total_start,
        'outer_details': outer_details,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        y_true=y,
        y_pred=outer_oof,
        altitude=altitude,
        groups=groups,
    )
    print(json.dumps({'nested_oof_score': payload['nested_oof_score']}))


if __name__ == '__main__':
    main()
