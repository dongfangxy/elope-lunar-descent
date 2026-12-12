#!/usr/bin/env python
"""A1: sparse-regime augmentation experiment.

The ELOPE score is dominated by a handful of low-event-rate sequences, but the
28 training sequences contain only a few such cases.  This experiment thins the
events of dense training sequences to several target rates, recomputes the same
71-dimensional motion/timesurface features, and retrains the LightGBM prior on
the augmented set.  Variants stay grouped with their parent sequence in every
cross-validation split, so the OOF comparison against the original-only model
remains leakage free.

The script reports the raw-model OOF score (same metric as the official
scorer) for the control and for each augmentation setting, plus per-sequence
scores so the sparse tail can be inspected directly.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.io import load_sequence
from src.features.window_features import build_motion_timesurface_features_for_sequence
from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig
from src.validation.cv import group_cv_eval
from src.validation.metrics import normalized_velocity_score

# Sequences whose event rate is below this threshold are treated as the sparse
# tail for reporting (matches the 2026-11-05 diagnosis: 4/9/18/19/22/25).
SPARSE_SEQUENCES = (4, 9, 18, 19, 22, 25)


def parse_rates(text: str) -> list[float]:
    rates = sorted({float(v) for v in text.split(',') if v.strip()})
    if not rates or any((not np.isfinite(r)) or r <= 0 for r in rates):
        raise argparse.ArgumentTypeError('rates must be positive finite numbers')
    return rates


def thin_sequence(seq, target_rate: float, rng: np.random.Generator):
    """Return a copy of ``seq`` keeping ``target_rate * duration`` events."""
    n = seq.events_t_sec.size
    duration = float(seq.timestamps_sec[-1] - seq.timestamps_sec[0])
    target = int(round(target_rate * duration))
    if target >= n or target <= 0:
        return None
    keep = np.sort(rng.choice(n, size=target, replace=False))
    return replace(
        seq,
        events_x=seq.events_x[keep],
        events_y=seq.events_y[keep],
        events_p=seq.events_p[keep],
        events_t_sec=seq.events_t_sec[keep],
    )


def build_variant_features(seq, rates, seeds, builder_kwargs, rng_seed):
    variants = []
    for rate in rates:
        for seed in range(seeds):
            rng = np.random.default_rng(rng_seed + int(rate) * 17 + seed * 100003)
            thinned = thin_sequence(seq, rate, rng)
            if thinned is None:
                continue
            started = time.perf_counter()
            x = build_motion_timesurface_features_for_sequence(thinned, **builder_kwargs)
            variants.append(
                {
                    'x': np.asarray(x, dtype=np.float64),
                    'rate': float(rate),
                    'seed': int(seed),
                    'seconds': time.perf_counter() - started,
                }
            )
    return variants


def per_sequence_scores(y_true, y_pred, altitude, groups):
    scores = {}
    for g in np.unique(groups):
        mask = groups == g
        scores[int(g)] = float(
            normalized_velocity_score(y_true[mask], y_pred[mask], altitude[mask], groups[mask])
        )
    return scores


def augmented_oof(x_orig, y_orig, alt_orig, groups_orig, x_var, y_var, alt_var, groups_var,
                  cfg, n_splits, weight_exponent, variant_weight):
    n_orig = len(y_orig)
    x_all = np.vstack([x_orig, x_var])
    y_all = np.vstack([y_orig, y_var])
    alt_all = np.concatenate([alt_orig, alt_var])
    groups_all = np.concatenate([groups_orig, groups_var])
    is_variant = np.concatenate([np.zeros(n_orig, dtype=bool), np.ones(len(y_var), dtype=bool)])

    weights = np.abs(alt_all) ** (-weight_exponent)
    weights[is_variant] *= variant_weight

    oof = np.full_like(y_orig, np.nan)
    fold_scores = []
    for fold, (train_idx, valid_idx) in enumerate(
        GroupKFold(n_splits=n_splits).split(x_orig, y_orig, groups_orig), start=1
    ):
        valid_groups = set(np.unique(groups_orig[valid_idx]).tolist())
        train_mask = np.isin(groups_all, list(valid_groups), invert=True)
        model = BaselineRegressor(cfg)
        model.fit(x_all[train_mask], y_all[train_mask], sample_weight=weights[train_mask])
        pred = model.predict(x_orig[valid_idx])
        oof[valid_idx] = pred
        fold_scores.append(
            float(normalized_velocity_score(y_orig[valid_idx], pred, alt_orig[valid_idx], groups_orig[valid_idx]))
        )
    if not np.all(np.isfinite(oof)):
        raise RuntimeError('augmented OOF is incomplete')
    return oof, fold_scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', default='elope_dataset')
    parser.add_argument('--feature-cache', default='outputs/runs/event_encoder_pretrain/frames_cache_f241.npz')
    parser.add_argument('--rates', default='300,1000,3000,10000')
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--variant-weight', type=float, default=1.0)
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--weight-exp', type=float, default=2.0)
    parser.add_argument('--window-sec', type=float, default=0.5)
    parser.add_argument('--flow-tau', type=float, default=0.05)
    parser.add_argument('--motion-cap', type=float, default=200.0)
    parser.add_argument('--motion-f', type=float, default=241.4)
    parser.add_argument('--motion-window', type=float, default=0.2)
    parser.add_argument('--n-estimators', type=int, default=500)
    parser.add_argument('--lgbm-num-leaves', type=int, default=31)
    parser.add_argument('--lgbm-min-child-samples', type=int, default=40)
    parser.add_argument('--lgbm-learning-rate', type=float, default=0.03)
    parser.add_argument('--lgbm-reg-alpha', type=float, default=0.0)
    parser.add_argument('--lgbm-reg-lambda', type=float, default=1.0)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--variant-cache', default=None)
    parser.add_argument('--out-json', required=True)
    parser.add_argument('--out-npz', required=True)
    args = parser.parse_args()

    rates = parse_rates(args.rates)
    paths = sorted(glob.glob(str(Path(args.dataset_root) / 'train' / '*.npz')))
    if len(paths) != 28:
        raise SystemExit(f'expected 28 training sequences, found {len(paths)}')

    cache = np.load(args.feature_cache, allow_pickle=False)
    x_orig = np.asarray(cache['x'], dtype=np.float64)
    y_orig = np.asarray(cache['y'], dtype=np.float64)
    alt_orig = np.abs(np.asarray(cache['altitude'], dtype=np.float64))
    groups_orig = np.asarray(cache['groups'], dtype=np.int64)
    if x_orig.shape != (28 * 120, 71) or y_orig.shape != (28 * 120, 3):
        raise SystemExit(f'unexpected cache shapes: {x_orig.shape} {y_orig.shape}')

    cfg = BaselineRegressorConfig(
        model_type='lightgbm',
        n_estimators=args.n_estimators,
        lgbm_learning_rate=args.lgbm_learning_rate,
        lgbm_num_leaves=args.lgbm_num_leaves,
        lgbm_min_child_samples=args.lgbm_min_child_samples,
        lgbm_reg_alpha=args.lgbm_reg_alpha,
        lgbm_reg_lambda=args.lgbm_reg_lambda,
        random_state=args.random_state,
        n_jobs=1,
    )

    started = time.perf_counter()
    control = group_cv_eval(
        x_orig, y_orig, alt_orig, groups_orig,
        n_splits=args.n_splits, cfg=cfg, return_oof=True, weight_exponent=args.weight_exp,
    )
    control_seconds = time.perf_counter() - started
    control_seq = per_sequence_scores(y_orig, control['oof_pred'], alt_orig, groups_orig)
    print(f"control raw OOF = {control['mean_score']:.6f}  ({control_seconds:.1f}s)", flush=True)

    builder_kwargs = dict(
        window_sec=args.window_sec,
        tau=args.flow_tau,
        grid_size=0,
        motion_cap=args.motion_cap,
        motion_f=args.motion_f,
        motion_window=args.motion_window,
    )

    variant_cache = Path(args.variant_cache) if args.variant_cache else None
    if variant_cache is not None and variant_cache.exists():
        cached = np.load(variant_cache, allow_pickle=True)
        x_var = cached['x']
        y_var = cached['y']
        alt_var = cached['alt']
        group_var = cached['group']
        meta = json.loads(str(cached['meta']))
        print(f'loaded {len(meta)} variant features from {variant_cache}', flush=True)
    else:
        x_variants, y_variants, alt_variants, group_variants, meta = [], [], [], [], []
        for i, path in enumerate(paths):
            seq = load_sequence(path)
            mask = groups_orig == i
            if not np.allclose(y_orig[mask], seq.traj[:, 3:6]) or not np.allclose(alt_orig[mask], -seq.traj[:, 2]):
                raise SystemExit(f'feature cache does not match training sequence {i}')
            duration = float(seq.timestamps_sec[-1] - seq.timestamps_sec[0])
            observed_rate = seq.events_t_sec.size / duration
            made = 0
            for rate in rates:
                if observed_rate <= rate * 1.5:
                    continue
                variants = build_variant_features(
                    seq, [rate], args.seeds, builder_kwargs, rng_seed=1000 + i * 7919
                )
                for v in variants:
                    x_variants.append(v['x'])
                    y_variants.append(seq.traj[:, 3:6])
                    alt_variants.append(-seq.traj[:, 2])
                    group_variants.append(np.full(len(seq.timestamps_sec), i, dtype=np.int64))
                    meta.append({'sequence': i, 'rate': rate, 'seed': v['seed'],
                                 'observed_rate': observed_rate, 'seconds': v['seconds']})
                    made += 1
            print(f'seq {i:2d}: {observed_rate:9.0f} ev/s -> {made} variants', flush=True)
            del seq
            gc.collect()

        if not x_variants:
            raise SystemExit('no augmented variants were produced')
        x_var = np.vstack(x_variants)
        y_var = np.vstack(y_variants)
        alt_var = np.concatenate(alt_variants)
        group_var = np.concatenate(group_variants)
        if variant_cache is not None:
            variant_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                variant_cache,
                x=x_var,
                y=y_var,
                alt=alt_var,
                group=group_var,
                meta=np.array(json.dumps(meta)),
            )
            print(f'wrote variant cache {variant_cache}', flush=True)
    print(f'augmented pool: {len(y_var)} samples from {len(meta)} variants', flush=True)

    started = time.perf_counter()
    aug_oof, aug_folds = augmented_oof(
        x_orig, y_orig, alt_orig, groups_orig,
        x_var, y_var, alt_var, group_var,
        cfg=cfg, n_splits=args.n_splits, weight_exponent=args.weight_exp,
        variant_weight=args.variant_weight,
    )
    aug_seconds = time.perf_counter() - started
    aug_score = float(normalized_velocity_score(y_orig, aug_oof, alt_orig, groups_orig))
    aug_seq = per_sequence_scores(y_orig, aug_oof, alt_orig, groups_orig)
    print(f'augmented raw OOF = {aug_score:.6f}  ({aug_seconds:.1f}s)', flush=True)

    sparse_mask = np.isin(groups_orig, SPARSE_SEQUENCES)
    summary = {
        'control': {
            'mean_score': float(control['mean_score']),
            'sparse_subset_mean': float(normalized_velocity_score(
                y_orig[sparse_mask], control['oof_pred'][sparse_mask], alt_orig[sparse_mask], groups_orig[sparse_mask])),
            'per_sequence': control_seq,
        },
        'augmented': {
            'mean_score': aug_score,
            'sparse_subset_mean': float(normalized_velocity_score(
                y_orig[sparse_mask], aug_oof[sparse_mask], alt_orig[sparse_mask], groups_orig[sparse_mask])),
            'per_sequence': aug_seq,
            'fold_scores': aug_folds,
        },
        'config': {
            'rates': rates,
            'seeds': args.seeds,
            'variant_weight': args.variant_weight,
            'n_variants': len(meta),
            'n_augmented_samples': int(len(y_var)),
            'window_sec': args.window_sec,
            'motion_f': args.motion_f,
            'motion_window': args.motion_window,
            'weight_exp': args.weight_exp,
            'model': {
                'n_estimators': args.n_estimators,
                'lgbm_num_leaves': args.lgbm_num_leaves,
                'lgbm_min_child_samples': args.lgbm_min_child_samples,
                'lgbm_learning_rate': args.lgbm_learning_rate,
                'random_state': args.random_state,
            },
        },
        'variants': meta,
        'control_seconds': control_seconds,
        'augmented_seconds': aug_seconds,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
    np.savez(
        args.out_npz,
        y_true=y_orig,
        altitude=alt_orig,
        groups=groups_orig,
        control_oof=control['oof_pred'],
        augmented_oof=aug_oof,
    )

    print('\nper-sequence (control -> augmented):', flush=True)
    for i in range(28):
        tag = 'S' if i in SPARSE_SEQUENCES else ' '
        delta = 100.0 * (aug_seq[i] - control_seq[i]) / control_seq[i]
        print(f'{tag} {i:2d}: {control_seq[i]:.4f} -> {aug_seq[i]:.4f}  ({delta:+.1f}%)', flush=True)
    print(f"\ncontrol  mean {control['mean_score']:.6f} sparse {summary['control']['sparse_subset_mean']:.6f}")
    print(f"augmented mean {aug_score:.6f} sparse {summary['augmented']['sparse_subset_mean']:.6f}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
