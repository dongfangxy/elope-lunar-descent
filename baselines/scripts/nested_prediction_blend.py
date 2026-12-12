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

from scripts.nested_adaptive_selection import (  # noqa: E402
    _build_feature_variants,
    _load_cache,
)
from src.models.baseline_regressor import (  # noqa: E402
    BaselineRegressor,
    BaselineRegressorConfig,
)
from src.models.smoothing import smooth_velocity_sequences  # noqa: E402
from src.validation.cv import group_cv_eval  # noqa: E402
from src.validation.metrics import (  # noqa: E402
    normalized_velocity_score,
    velocity_vector_rmse,
)


SOURCE_FILES = (
    'scripts/nested_prediction_blend.py',
    'scripts/nested_adaptive_selection.py',
    'src/features/window_features.py',
    'src/models/motion_field.py',
    'src/models/baseline_regressor.py',
    'src/models/smoothing.py',
    'src/validation/cv.py',
    'src/validation/metrics.py',
)


def _parse_weights(value: str) -> list[float]:
    try:
        weights = [float(item.strip()) for item in value.split(',') if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('blend weights must be numeric') from exc
    if not weights or any(
        not np.isfinite(weight) or weight < 0.0 or weight > 1.0
        for weight in weights
    ):
        raise argparse.ArgumentTypeError('blend weights must be finite in [0, 1]')
    return weights


def _parse_windows(value: str) -> list[int]:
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


def _fit_predict(
    features: np.ndarray,
    y: np.ndarray,
    altitude: np.ndarray,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    cfg: BaselineRegressorConfig,
    weight_exponent: float,
) -> np.ndarray:
    sample_weight = np.abs(altitude[train_index]) ** (-weight_exponent)
    model = BaselineRegressor(cfg).fit(
        features[train_index], y[train_index], sample_weight=sample_weight
    )
    return model.predict(features[valid_index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument(
        '--blend-weights', type=_parse_weights, default=[0.0, 0.25, 0.5, 0.75, 1.0]
    )
    parser.add_argument(
        '--smooth-windows', type=_parse_windows, default=[0, 43, 71]
    )
    parser.add_argument('--outer-splits', type=int, default=5)
    parser.add_argument('--inner-splits', type=int, default=4)
    parser.add_argument('--weight-exp', type=float, default=3.0)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-npz', type=Path, required=True)
    args = parser.parse_args()

    x, y, altitude, groups, cache_metadata = _load_cache(args.cache)
    variants = _build_feature_variants(x)
    baseline_features = variants['motion_timesurface_71']
    confidence_features = variants['confidence_100']
    unique_groups = np.unique(groups)
    if args.outer_splits < 2 or args.outer_splits > unique_groups.size:
        raise ValueError('invalid outer_splits')
    if args.inner_splits < 2 or args.inner_splits >= unique_groups.size:
        raise ValueError('invalid inner_splits')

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
    splitter = GroupKFold(n_splits=args.outer_splits)

    for outer_fold, (train_index, valid_index) in enumerate(
        splitter.split(x, y, groups=groups), start=1
    ):
        fold_start = perf_counter()
        inner_predictions = {}
        for name, features in (
            ('baseline', baseline_features),
            ('confidence', confidence_features),
        ):
            inner_result = group_cv_eval(
                features[train_index],
                y[train_index],
                altitude[train_index],
                groups[train_index],
                n_splits=args.inner_splits,
                cfg=cfg,
                return_oof=True,
                weight_exponent=args.weight_exp,
            )
            inner_predictions[name] = np.asarray(
                inner_result.pop('oof_pred'), dtype=np.float64
            )

        candidate_rows = []
        for confidence_weight in args.blend_weights:
            blended = (
                (1.0 - confidence_weight) * inner_predictions['baseline']
                + confidence_weight * inner_predictions['confidence']
            )
            for smooth_window in args.smooth_windows:
                prediction = smooth_velocity_sequences(
                    blended, groups[train_index], smooth_window
                )
                candidate_rows.append(
                    {
                        'confidence_weight': confidence_weight,
                        'smooth_window': smooth_window,
                        'score': normalized_velocity_score(
                            y[train_index],
                            prediction,
                            altitude[train_index],
                            groups[train_index],
                        ),
                    }
                )
        selected = min(
            candidate_rows,
            key=lambda row: (
                row['score'],
                args.blend_weights.index(row['confidence_weight']),
                args.smooth_windows.index(row['smooth_window']),
            ),
        )

        outer_baseline = _fit_predict(
            baseline_features,
            y,
            altitude,
            train_index,
            valid_index,
            cfg,
            args.weight_exp,
        )
        outer_confidence = _fit_predict(
            confidence_features,
            y,
            altitude,
            train_index,
            valid_index,
            cfg,
            args.weight_exp,
        )
        confidence_weight = selected['confidence_weight']
        outer_prediction = (
            (1.0 - confidence_weight) * outer_baseline
            + confidence_weight * outer_confidence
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
                    row['confidence_weight'],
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
        print(
            json.dumps(
                {
                    'outer_fold': outer_fold,
                    'selected': selected,
                    'outer_score': detail['outer_score'],
                    'seconds': detail['seconds'],
                }
            ),
            flush=True,
        )

    if not np.isfinite(outer_oof).all():
        raise RuntimeError('nested blend OOF predictions are incomplete')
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
            'blend_weights': args.blend_weights,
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
