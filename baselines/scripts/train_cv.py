from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import lightgbm
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import list_npz_files, load_sequence
from src.features.window_features import (
    build_adaptive_spectral_confidence_features_for_sequence,
    build_adaptive_spectral_features_for_sequence,
    build_enhanced_features_for_sequence,
    build_features_for_sequence,
    build_labels_for_sequence,
    build_motion_timesurface_features_for_sequence,
    build_timesurface_features_for_sequence,
)
from src.models.baseline_regressor import BaselineRegressorConfig
from src.models.smoothing import smooth_velocity_sequences
from src.validation.cv import group_cv_eval
from src.validation.metrics import normalized_velocity_score, velocity_vector_rmse


SOURCE_FILES = (
    'scripts/train_cv.py',
    'src/validation/cv.py',
    'src/validation/metrics.py',
    'src/models/baseline_regressor.py',
    'src/models/contrast_maximization.py',
    'src/models/motion_field.py',
    'src/features/window_features.py',
    'src/data/io.py',
)

FEATURE_BUILDERS = {
    'adaptive_spectral_confidence': build_adaptive_spectral_confidence_features_for_sequence,
    'adaptive_spectral_cmax': build_adaptive_spectral_features_for_sequence,
    'baseline': build_features_for_sequence,
    'enhanced': build_enhanced_features_for_sequence,
    'timesurface': build_timesurface_features_for_sequence,
    'motion_timesurface': build_motion_timesurface_features_for_sequence,
}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('value must be greater than 0')
    return parsed


def _at_least_two(value: str) -> int:
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError('value must be at least 2')
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError('value must be non-negative')
    return parsed


def _nonzero_int(value: str) -> int:
    parsed = int(value)
    if parsed == 0:
        raise argparse.ArgumentTypeError('value must not be 0')
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError('value must be finite and greater than 0')
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError('value must be finite and non-negative')
    return parsed


def _source_sha256() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative_path in SOURCE_FILES:
        path = ROOT / relative_path
        hashes[relative_path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _rescore_folds(
    result: dict,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    altitude: np.ndarray,
    groups: np.ndarray,
) -> None:
    result['fold_scores_unsmoothed'] = result['fold_scores']
    result['fold_vector_rmse_unsmoothed'] = result['fold_vector_rmse']
    result['fold_details_unsmoothed'] = result['fold_details']

    fold_scores = []
    fold_vector_rmse = []
    fold_details = []
    for detail in result['fold_details_unsmoothed']:
        valid_ids = np.asarray(detail['valid_sequence_ids'])
        valid_mask = np.isin(groups, valid_ids)
        normalized_score = normalized_velocity_score(
            y_true[valid_mask],
            y_pred[valid_mask],
            altitude[valid_mask],
            groups[valid_mask],
        )
        vector_rmse = velocity_vector_rmse(
            y_true[valid_mask], y_pred[valid_mask]
        )
        fold_scores.append(normalized_score)
        fold_vector_rmse.append(vector_rmse)
        fold_details.append(
            {
                **detail,
                'normalized_score': normalized_score,
                'vector_rmse': vector_rmse,
            }
        )

    result['fold_scores'] = fold_scores
    result['fold_vector_rmse'] = fold_vector_rmse
    result['fold_details'] = fold_details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', type=Path, default=Path('elope_dataset'))
    parser.add_argument('--window-sec', type=_positive_float, default=0.2)
    parser.add_argument(
        '--features',
        type=str,
        choices=tuple(FEATURE_BUILDERS),
        default='baseline',
    )
    parser.add_argument(
        '--flow-grid-size',
        type=_nonnegative_int,
        default=8,
        help='fine-grid size for enhanced features (0 disables the fine grid)',
    )
    parser.add_argument(
        '--flow-tau',
        type=_positive_float,
        default=0.05,
        help='time-surface decay constant (seconds) for timesurface features',
    )
    parser.add_argument(
        '--flow-tau-list',
        type=str,
        default='',
        help='comma-separated tau values for multi-scale timesurface features '
             '(overrides --flow-tau)',
    )
    parser.add_argument(
        '--weight-exp',
        type=_nonnegative_float,
        default=0.0,
        help='altitude weighting exponent (1.0 => w=1/altitude, metric-aligned)',
    )
    parser.add_argument(
        '--smooth-window',
        type=_nonnegative_int,
        default=0,
        help='Savitzky-Golay smoothing window per sequence (0 disables)',
    )
    parser.add_argument(
        '--motion-cap',
        type=_positive_float,
        default=200.0,
        help='absolute clipping limit for motion-field velocity features',
    )
    parser.add_argument(
        '--motion-focal',
        type=_positive_float,
        default=241.4,
        help='camera focal length px (paper: generated with 1.207 -> 241.4)',
    )
    parser.add_argument(
        '--motion-window',
        type=_positive_float,
        default=0.2,
        help='optical-flow frame half-window for the motion-field feature',
    )
    parser.add_argument('--cmax-min-half-window', type=_positive_float, default=0.1)
    parser.add_argument('--cmax-max-half-window', type=_positive_float, default=0.5)
    parser.add_argument('--cmax-min-events', type=_positive_int, default=7000)
    parser.add_argument('--cmax-max-events', type=_positive_int, default=12000)
    parser.add_argument('--cmax-cutoff-sigma', type=_positive_float, default=30.0)
    parser.add_argument('--cmax-step-xy', type=_positive_float, default=20.0)
    parser.add_argument('--cmax-step-z', type=_positive_float, default=15.0)
    parser.add_argument('--cmax-search-passes', type=_positive_int, default=1)
    parser.add_argument(
        '--model-type',
        choices=('random_forest', 'hist_gradient_boosting', 'lightgbm'),
        default='random_forest',
    )
    parser.add_argument('--n-splits', type=_at_least_two, default=5)
    parser.add_argument('--n-estimators', type=_positive_int, default=300)
    parser.add_argument('--max-depth', type=_positive_int, default=20)
    parser.add_argument('--min-samples-leaf', type=_positive_int, default=2)
    parser.add_argument('--random-state', type=_nonnegative_int, default=42)
    parser.add_argument('--n-jobs', type=_nonzero_int, default=-1)
    parser.add_argument('--hgb-max-iter', type=_positive_int, default=300)
    parser.add_argument('--hgb-learning-rate', type=_positive_float, default=0.05)
    parser.add_argument('--hgb-max-leaf-nodes', type=_at_least_two, default=31)
    parser.add_argument('--hgb-min-samples-leaf', type=_positive_int, default=10)
    parser.add_argument('--hgb-l2-regularization', type=_nonnegative_float, default=1.0)
    parser.add_argument('--lgbm-learning-rate', type=_positive_float, default=0.03)
    parser.add_argument('--lgbm-num-leaves', type=_at_least_two, default=15)
    parser.add_argument('--lgbm-min-child-samples', type=_positive_int, default=20)
    parser.add_argument('--lgbm-reg-alpha', type=_nonnegative_float, default=0.0)
    parser.add_argument('--lgbm-reg-lambda', type=_nonnegative_float, default=1.0)
    parser.add_argument('--max-sequences', type=_positive_int)
    parser.add_argument('--output-json', type=Path, default=Path('outputs/cv_result.json'))
    parser.add_argument('--output-npz', type=Path, default=Path('outputs/cv_oof.npz'))
    parser.add_argument(
        '--output-feature-cache',
        type=Path,
        help='optional NPZ cache containing the exact assembled feature matrix',
    )
    parser.add_argument('--plot-dir', type=Path, default=Path('outputs/plots'))
    args = parser.parse_args()

    train_dir = args.dataset_root / 'train'
    train_files = list_npz_files(train_dir)
    if not train_files:
        raise FileNotFoundError(f'No training NPZ files found in {train_dir}')
    if args.max_sequences is not None:
        train_files = train_files[: args.max_sequences]
    if len(train_files) < args.n_splits:
        raise ValueError(
            'n_splits cannot exceed the number of selected training files: '
            f'{args.n_splits} > {len(train_files)}'
        )

    feature_builder = FEATURE_BUILDERS[args.features]
    flow_taus = (
        [float(v) for v in args.flow_tau_list.split(',') if v.strip()]
        if args.flow_tau_list
        else args.flow_tau
    )
    x_list = []
    y_list = []
    altitude_list = []
    g_list = []
    train_sequence_ids: list[str] = []
    feature_build_by_sequence = []
    feature_build_start = perf_counter()
    for fp in train_files:
        sequence_start = perf_counter()
        seq = load_sequence(fp)
        if args.features in {'adaptive_spectral_cmax', 'adaptive_spectral_confidence'}:
            x = feature_builder(
                seq,
                window_sec=args.window_sec,
                tau=flow_taus,
                motion_cap=args.motion_cap,
                cmax_min_half_window=args.cmax_min_half_window,
                cmax_max_half_window=args.cmax_max_half_window,
                cmax_min_events=args.cmax_min_events,
                cmax_max_events=args.cmax_max_events,
                cmax_cutoff_sigma=args.cmax_cutoff_sigma,
                cmax_step_xy=args.cmax_step_xy,
                cmax_step_z=args.cmax_step_z,
                cmax_search_passes=args.cmax_search_passes,
            )
        elif args.features == 'motion_timesurface':
            x = feature_builder(
                seq,
                window_sec=args.window_sec,
                tau=flow_taus,
                motion_cap=args.motion_cap,
                motion_f=args.motion_focal,
                motion_window=args.motion_window,
            )
        elif args.features == 'timesurface':
            x = feature_builder(
                seq,
                window_sec=args.window_sec,
                tau=flow_taus,
            )
        elif args.features == 'enhanced':
            x = feature_builder(
                seq, window_sec=args.window_sec, grid_size=args.flow_grid_size
            )
        else:
            x = feature_builder(seq, window_sec=args.window_sec)
        y = build_labels_for_sequence(seq)
        altitude = np.asarray(seq.traj[:, 2], dtype=np.float64)
        g = np.full(shape=(x.shape[0],), fill_value=int(seq.sequence_id), dtype=np.int64)
        x_list.append(x)
        y_list.append(y)
        altitude_list.append(altitude)
        g_list.append(g)
        train_sequence_ids.append(str(seq.sequence_id))
        elapsed = perf_counter() - sequence_start
        feature_build_by_sequence.append(
            {
                'sequence_id': str(seq.sequence_id),
                'sample_count': int(x.shape[0]),
                'feature_count': int(x.shape[1]),
                'seconds': elapsed,
            }
        )
        print(
            f'features sequence={seq.sequence_id} shape={x.shape} seconds={elapsed:.3f}',
            file=sys.stderr,
        )

    x_all = np.vstack(x_list)
    y_all = np.vstack(y_list)
    altitude_all = np.concatenate(altitude_list)
    groups = np.concatenate(g_list)
    feature_build_seconds = perf_counter() - feature_build_start
    source_sha256 = _source_sha256()

    feature_cache_info = None
    if args.output_feature_cache is not None:
        cache_metadata = {
            'schema_version': 1,
            'dataset_root': str(args.dataset_root.resolve()),
            'features': args.features,
            'window_sec': args.window_sec,
            'flow_grid_size': args.flow_grid_size,
            'flow_tau': args.flow_tau,
            'flow_tau_list': args.flow_tau_list,
            'motion_cap': args.motion_cap,
            'cmax': {
                'min_half_window_sec': args.cmax_min_half_window,
                'max_half_window_sec': args.cmax_max_half_window,
                'min_events': args.cmax_min_events,
                'max_events': args.cmax_max_events,
                'cutoff_sigma': args.cmax_cutoff_sigma,
                'step_xy': args.cmax_step_xy,
                'step_z': args.cmax_step_z,
                'search_passes': args.cmax_search_passes,
            },
            'train_sequence_ids': train_sequence_ids,
            'source_sha256': source_sha256,
        }
        args.output_feature_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output_feature_cache,
            x=x_all,
            y=y_all,
            altitude=altitude_all,
            groups=groups,
            metadata_json=np.asarray(json.dumps(cache_metadata, sort_keys=True)),
        )
        feature_cache_info = {
            'path': str(args.output_feature_cache),
            'sha256': hashlib.sha256(
                args.output_feature_cache.read_bytes()
            ).hexdigest(),
        }

    cfg = BaselineRegressorConfig(
        model_type=args.model_type,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        hgb_max_iter=args.hgb_max_iter,
        hgb_learning_rate=args.hgb_learning_rate,
        hgb_max_leaf_nodes=args.hgb_max_leaf_nodes,
        hgb_min_samples_leaf=args.hgb_min_samples_leaf,
        hgb_l2_regularization=args.hgb_l2_regularization,
        lgbm_learning_rate=args.lgbm_learning_rate,
        lgbm_num_leaves=args.lgbm_num_leaves,
        lgbm_min_child_samples=args.lgbm_min_child_samples,
        lgbm_reg_alpha=args.lgbm_reg_alpha,
        lgbm_reg_lambda=args.lgbm_reg_lambda,
    )
    result = group_cv_eval(
        x_all,
        y_all,
        altitude_all,
        groups,
        n_splits=args.n_splits,
        cfg=cfg,
        return_oof=True,
        weight_exponent=args.weight_exp,
    )
    oof_pred = np.asarray(result.pop('oof_pred'), dtype=np.float64)
    if args.smooth_window > 0:
        oof_smooth = smooth_velocity_sequences(oof_pred, groups, args.smooth_window)
        result['mean_score_unsmoothed'] = result['mean_score']
        result['mean_vector_rmse_unsmoothed'] = result['mean_vector_rmse']
        _rescore_folds(
            result, y_all, oof_smooth, altitude_all, groups
        )
        result['mean_score'] = normalized_velocity_score(
            y_all, oof_smooth, altitude_all, groups
        )
        result['mean_vector_rmse'] = velocity_vector_rmse(y_all, oof_smooth)
        oof_pred = oof_smooth
    result['run_config'] = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'dataset_root': str(args.dataset_root.resolve()),
        'window_sec': args.window_sec,
        'features': args.features,
        'flow_grid_size': args.flow_grid_size,
        'flow_tau': args.flow_tau,
        'flow_tau_list': args.flow_tau_list,
        'motion_cap': args.motion_cap,
        'cmax': {
            'min_half_window_sec': args.cmax_min_half_window,
            'max_half_window_sec': args.cmax_max_half_window,
            'min_events': args.cmax_min_events,
            'max_events': args.cmax_max_events,
            'cutoff_sigma': args.cmax_cutoff_sigma,
            'step_xy': args.cmax_step_xy,
            'step_z': args.cmax_step_z,
            'search_passes': args.cmax_search_passes,
        },
        'weight_exponent': args.weight_exp,
        'smooth_window': args.smooth_window,
        'model_type': args.model_type,
        'n_splits': args.n_splits,
        'max_sequences': args.max_sequences,
        'train_sequence_ids': train_sequence_ids,
        'sample_count': int(x_all.shape[0]),
        'feature_count': int(x_all.shape[1]),
        'feature_build': {
            'seconds_total': feature_build_seconds,
            'per_sequence': feature_build_by_sequence,
        },
        'feature_cache': feature_cache_info,
        'model': asdict(cfg),
        'runtime': {
            'python': platform.python_version(),
            'python_executable': sys.executable,
            'numpy': np.__version__,
            'scikit_learn': sklearn.__version__,
            'lightgbm': lightgbm.__version__,
        },
        'source_sha256': source_sha256,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        y_true=y_all,
        y_pred=oof_pred,
        altitude=altitude_all,
        groups=groups,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'oof_npz={args.output_npz}')

    try:
        import matplotlib.pyplot as plt

        args.plot_dir.mkdir(parents=True, exist_ok=True)

        fig = plt.figure(figsize=(6, 3))
        ax = fig.add_subplot(1, 1, 1)
        folds = np.arange(1, len(result['fold_scores']) + 1)
        ax.plot(folds, result['fold_scores'], marker='o')
        ax.set_xlabel('fold')
        ax.set_ylabel(result['metric_name'])
        ax.set_title('GroupKFold Normalized Velocity Error')
        fig.tight_layout()
        fig.savefig(args.plot_dir / 'cv_scores.png', dpi=150)
        plt.close(fig)

        fig = plt.figure(figsize=(12, 4))
        names = ['vx', 'vy', 'vz']
        for i in range(3):
            ax = fig.add_subplot(1, 3, i + 1)
            ax.scatter(y_all[:, i], oof_pred[:, i], s=5, alpha=0.25)
            lim_min = float(min(y_all[:, i].min(), oof_pred[:, i].min()))
            lim_max = float(max(y_all[:, i].max(), oof_pred[:, i].max()))
            ax.plot([lim_min, lim_max], [lim_min, lim_max], linestyle='--', linewidth=1)
            ax.set_title(f'{names[i]} true vs pred')
            ax.set_xlabel('true')
            ax.set_ylabel('pred')
        fig.tight_layout()
        fig.savefig(args.plot_dir / 'cv_true_vs_pred.png', dpi=150)
        plt.close(fig)

        fig = plt.figure(figsize=(12, 4))
        residual = oof_pred - y_all
        for i in range(3):
            ax = fig.add_subplot(1, 3, i + 1)
            ax.hist(residual[:, i], bins=40)
            ax.set_title(f'{names[i]} residual')
            ax.set_xlabel('pred - true')
            ax.set_ylabel('freq')
        fig.tight_layout()
        fig.savefig(args.plot_dir / 'cv_residual_hist.png', dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f'warning: failed to create CV plots: {exc}', file=sys.stderr)


if __name__ == '__main__':
    main()
