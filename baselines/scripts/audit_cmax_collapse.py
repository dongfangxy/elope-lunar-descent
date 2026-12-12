from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import load_sequence
from src.models.contrast_maximization import (
    PreparedCMaxWindow,
    prepare_cmax_window,
    spectral_score,
    warp_jacobian_diagnostics,
)


DEFAULT_SEQUENCE_IDS = (
    '0004',
    '0023',
    '0009',
    '0015',
    '0018',
    '0013',
    '0022',
    '0016',
    '0000',
    '0001',
    '0002',
    '0003',
    '0005',
    '0006',
    '0007',
    '0008',
    '0010',
    '0011',
    '0012',
    '0014',
    '0017',
    '0019',
    '0020',
    '0021',
    '0024',
    '0025',
    '0026',
    '0027',
)
RESIDUAL_VZ_CANDIDATES = (-30.0, -15.0, 0.0, 15.0, 30.0)
COLLAPSE_WEIGHTS = (0.0, 0.1, 0.3, 1.0, 3.0)
CONTRACTION_MARGINS = (0.1, 0.25, 0.5, 1.0)
RANDOM_SEED = 20260810


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError('value must be positive')
    return parsed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _normalise_group_id(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    if isinstance(value, (np.integer, int)):
        return f'{int(value):04d}'
    text = str(value)
    if text.isdigit():
        return text.zfill(4)
    return text


def _sample_indices(length: int, count: int) -> np.ndarray:
    if length < 1:
        raise ValueError('cannot sample an empty trajectory')
    actual_count = min(int(count), length)
    edge = min(5, max((length - actual_count) // 2, 0))
    start = edge
    stop = length - 1 - edge
    if actual_count == 1:
        return np.array([(start + stop) // 2], dtype=np.int64)
    return np.unique(
        np.rint(np.linspace(start, stop, actual_count)).astype(np.int64)
    )


def _synthetic_audit() -> dict:
    rng = np.random.default_rng(RANDOM_SEED)
    event_count = 4096
    ex = rng.uniform(20.0, 179.0, event_count)
    ey = rng.uniform(20.0, 179.0, event_count)
    dt = rng.uniform(-0.1, 0.1, event_count)
    prepared = PreparedCMaxWindow(
        ex=ex,
        ey=ey,
        dt=dt,
        xc=ex - 99.5,
        yc=ey - 99.5,
        depth=np.full(event_count, 100.0),
        rotational_u=np.zeros(event_count),
        rotational_v=np.zeros(event_count),
        camera_to_world=np.eye(3),
        focal=173.0,
        half_window_sec=0.1,
        raw_event_count=event_count,
        used_event_count=event_count,
        plane_normal_camera=np.array([0.0, 0.0, 1.0]),
        range_center=100.0,
        body_rates=np.zeros(3),
    )
    rows = []
    for velocity_z in (0.0, 500.0, 900.0, 950.0, 1000.0, 1200.0):
        diagnostics = warp_jacobian_diagnostics(
            prepared,
            np.array([0.0, 0.0, velocity_z]),
            grid_size=11,
            time_samples=7,
        )
        rows.append(
            {
                'velocity_camera_z': velocity_z,
                **asdict(diagnostics),
            }
        )
    return {
        'seed': RANDOM_SEED,
        'constant_depth': 100.0,
        'half_window_sec': 0.1,
        'rows': rows,
    }


def _candidate_rows(prepared, prior_camera: np.ndarray) -> list[dict]:
    rows = []
    for residual_z in RESIDUAL_VZ_CANDIDATES:
        candidate = prior_camera.copy()
        candidate[2] += residual_z
        raw_score, valid_fraction = spectral_score(prepared, candidate)
        diagnostics_by_margin = {
            f'{margin:g}': warp_jacobian_diagnostics(
                prepared,
                candidate,
                grid_size=9,
                time_samples=5,
                contraction_margin=margin,
            )
            for margin in CONTRACTION_MARGINS
        }
        canonical = diagnostics_by_margin['1']
        rows.append(
            {
                'residual_camera_z': residual_z,
                'velocity_camera': candidate.tolist(),
                'spectral_score': raw_score,
                'valid_fraction': valid_fraction,
                'collapse_penalty': canonical.mean_penalty,
                'collapse_penalties_by_margin': {
                    key: diagnostics.mean_penalty
                    for key, diagnostics in diagnostics_by_margin.items()
                },
                'jacobian': asdict(canonical),
            }
        )
    return rows


def _select_candidate(rows: list[dict], weight: float, margin: float = 1.0) -> dict:
    margin_key = f'{margin:g}'

    def key(row: dict) -> tuple[float, float]:
        penalty = row['collapse_penalties_by_margin'][margin_key]
        objective = row['spectral_score'] - weight * penalty
        return objective, row['valid_fraction']

    selected = max(rows, key=key)
    selected_penalty = selected['collapse_penalties_by_margin'][margin_key]
    return {
        **selected,
        'selected_contraction_margin': margin,
        'selected_collapse_penalty': selected_penalty,
        'objective': (
            selected['spectral_score']
            - weight * selected_penalty
        ),
    }


def _normalised_error(prediction: np.ndarray, truth: np.ndarray, altitude: float) -> float:
    denominator = abs(float(altitude))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError('OOF absolute altitude must be finite and positive')
    return float(np.linalg.norm(prediction - truth) / denominator)


def _audit_oof(
    dataset_root: Path,
    oof_path: Path,
    max_sequences: int,
    timestamps_per_sequence: int,
) -> dict:
    with np.load(oof_path, allow_pickle=False) as data:
        required = {'y_true', 'y_pred', 'altitude', 'groups'}
        missing = required.difference(data.files)
        if missing:
            raise KeyError(f'OOF file is missing arrays: {sorted(missing)}')
        y_true = np.asarray(data['y_true'], dtype=np.float64)
        y_pred = np.asarray(data['y_pred'], dtype=np.float64)
        altitude = np.asarray(data['altitude'], dtype=np.float64)
        groups = np.asarray(data['groups'])
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != 3:
        raise ValueError('OOF y_true/y_pred must have equal shape (n, 3)')
    if altitude.shape != (y_true.shape[0],) or groups.shape != (y_true.shape[0],):
        raise ValueError('OOF altitude/groups must align with predictions')
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError('OOF velocities must be finite')

    normalised_groups = np.array(
        [_normalise_group_id(value) for value in groups], dtype='U16'
    )
    available = set(normalised_groups.tolist())
    sequence_ids = [
        sequence_id
        for sequence_id in DEFAULT_SEQUENCE_IDS
        if sequence_id in available
    ][:max_sequences]
    if not sequence_ids:
        raise ValueError('none of the configured audit sequences are present in OOF')

    records = []
    for sequence_id in sequence_ids:
        sequence_path = dataset_root / 'train' / f'{sequence_id}.npz'
        sequence = load_sequence(sequence_path)
        group_mask = normalised_groups == sequence_id
        sequence_pred = y_pred[group_mask]
        sequence_truth = y_true[group_mask]
        sequence_altitude = altitude[group_mask]
        sample_count = len(sequence.timestamps_sec)
        if sequence_pred.shape != (sample_count, 3):
            raise ValueError(
                f'OOF rows for {sequence_id} do not match trajectory: '
                f'{sequence_pred.shape} vs {(sample_count, 3)}'
            )

        masked_traj = sequence.traj.copy()
        masked_traj[:, :6] = np.nan
        masked_sequence = replace(sequence, traj=masked_traj)
        for index in _sample_indices(sample_count, timestamps_per_sequence):
            prepared = prepare_cmax_window(masked_sequence, int(index))
            prior_world = sequence_pred[index]
            prior_camera = prepared.camera_to_world.T @ prior_world
            candidates = _candidate_rows(prepared, prior_camera)
            truth_world = sequence_truth[index]
            selections = {}
            for weight in COLLAPSE_WEIGHTS:
                selected = _select_candidate(candidates, weight, margin=1.0)
                selected_camera = np.asarray(
                    selected['velocity_camera'], dtype=np.float64
                )
                selected_world = prepared.camera_to_world @ selected_camera
                selections[f'{weight:g}'] = {
                    'residual_camera_z': selected['residual_camera_z'],
                    'velocity_world': selected_world.tolist(),
                    'spectral_score': selected['spectral_score'],
                    'valid_fraction': selected['valid_fraction'],
                    'collapse_penalty': selected['selected_collapse_penalty'],
                    'objective': selected['objective'],
                    'evaluation_only_normalised_error': _normalised_error(
                        selected_world,
                        truth_world,
                        float(sequence_altitude[index]),
                    ),
                }
            margin_weight_selections = {}
            for margin in CONTRACTION_MARGINS:
                for weight in COLLAPSE_WEIGHTS:
                    config_key = f'm{margin:g}_w{weight:g}'
                    selected = _select_candidate(candidates, weight, margin=margin)
                    selected_camera = np.asarray(
                        selected['velocity_camera'], dtype=np.float64
                    )
                    selected_world = prepared.camera_to_world @ selected_camera
                    margin_weight_selections[config_key] = {
                        'contraction_margin': margin,
                        'collapse_weight': weight,
                        'residual_camera_z': selected['residual_camera_z'],
                        'velocity_world': selected_world.tolist(),
                        'spectral_score': selected['spectral_score'],
                        'valid_fraction': selected['valid_fraction'],
                        'collapse_penalty': selected['selected_collapse_penalty'],
                        'objective': selected['objective'],
                        'evaluation_only_normalised_error': _normalised_error(
                            selected_world,
                            truth_world,
                            float(sequence_altitude[index]),
                        ),
                    }
            for candidate in candidates:
                candidate_camera = np.asarray(
                    candidate['velocity_camera'], dtype=np.float64
                )
                candidate_world = prepared.camera_to_world @ candidate_camera
                candidate['evaluation_only_normalised_error'] = _normalised_error(
                    candidate_world,
                    truth_world,
                    float(sequence_altitude[index]),
                )
            records.append(
                {
                    'sequence_id': sequence_id,
                    'trajectory_index': int(index),
                    'timestamp_sec': float(sequence.timestamps_sec[index]),
                    'raw_event_count': prepared.raw_event_count,
                    'used_event_count': prepared.used_event_count,
                    'prior_world': prior_world.tolist(),
                    'prior_evaluation_only_normalised_error': _normalised_error(
                        prior_world,
                        truth_world,
                        float(sequence_altitude[index]),
                    ),
                    'candidate_diagnostics': candidates,
                    'selections_by_collapse_weight': selections,
                    'selections_by_margin_and_weight': margin_weight_selections,
                }
            )

    prior_errors = np.array(
        [row['prior_evaluation_only_normalised_error'] for row in records]
    )
    oracle_rows = [
        min(
            row['candidate_diagnostics'],
            key=lambda candidate: candidate['evaluation_only_normalised_error'],
        )
        for row in records
    ]
    oracle_errors = np.array(
        [row['evaluation_only_normalised_error'] for row in oracle_rows]
    )
    aggregate_by_weight = {}
    for weight in COLLAPSE_WEIGHTS:
        key = f'{weight:g}'
        selected = [row['selections_by_collapse_weight'][key] for row in records]
        errors = np.array(
            [item['evaluation_only_normalised_error'] for item in selected]
        )
        residuals = np.array([item['residual_camera_z'] for item in selected])
        penalties = np.array([item['collapse_penalty'] for item in selected])
        aggregate_by_weight[key] = {
            'mean_sampled_normalised_error': float(np.mean(errors)),
            'relative_change_vs_oof_prior': float(
                np.mean(errors) / np.mean(prior_errors) - 1.0
            ),
            'changed_candidate_count': int(np.count_nonzero(residuals)),
            'mean_selected_collapse_penalty': float(np.mean(penalties)),
            'max_selected_collapse_penalty': float(np.max(penalties)),
        }
    aggregate_by_margin_and_weight = {}
    for margin in CONTRACTION_MARGINS:
        for weight in COLLAPSE_WEIGHTS:
            config_key = f'm{margin:g}_w{weight:g}'
            selected = [
                row['selections_by_margin_and_weight'][config_key]
                for row in records
            ]
            errors = np.array(
                [item['evaluation_only_normalised_error'] for item in selected]
            )
            residuals = np.array([item['residual_camera_z'] for item in selected])
            penalties = np.array([item['collapse_penalty'] for item in selected])
            aggregate_by_margin_and_weight[config_key] = {
                'contraction_margin': margin,
                'collapse_weight': weight,
                'mean_sampled_normalised_error': float(np.mean(errors)),
                'relative_change_vs_oof_prior': float(
                    np.mean(errors) / np.mean(prior_errors) - 1.0
                ),
                'changed_candidate_count': int(np.count_nonzero(residuals)),
                'mean_selected_collapse_penalty': float(np.mean(penalties)),
                'max_selected_collapse_penalty': float(np.max(penalties)),
            }
    return {
        'sequence_ids': sequence_ids,
        'record_count': len(records),
        'prior_mean_sampled_normalised_error': float(np.mean(prior_errors)),
        'oracle_candidate_headroom': {
            'warning': 'uses truth after selection and is not deployable',
            'mean_sampled_normalised_error': float(np.mean(oracle_errors)),
            'relative_change_vs_oof_prior': float(
                np.mean(oracle_errors) / np.mean(prior_errors) - 1.0
            ),
            'nonzero_residual_count': int(
                np.count_nonzero(
                    [row['residual_camera_z'] for row in oracle_rows]
                )
            ),
        },
        'aggregate_by_collapse_weight': aggregate_by_weight,
        'aggregate_by_margin_and_weight': aggregate_by_margin_and_weight,
        'records': records,
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Audit geometric collapse risk around an OOF CMax prior.'
    )
    parser.add_argument('--dataset-root', type=Path, default=Path('elope_dataset'))
    parser.add_argument(
        '--oof-npz',
        type=Path,
        default=Path(
            'outputs/runs/lightgbm_motion_w2_leaf31_full_cv_20260810/cv_oof.npz'
        ),
    )
    parser.add_argument('--max-sequences', type=_positive_int, default=4)
    parser.add_argument('--timestamps-per-sequence', type=_positive_int, default=6)
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path('outputs/analysis/cmax_collapse_audit_20260810.json'),
    )
    args = parser.parse_args()
    if not args.oof_npz.is_file():
        raise FileNotFoundError(args.oof_npz)

    payload = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'fixed-grid ELOPE warp Jacobian audit',
        'status': 'diagnostic_only_not_nested_model_selection',
        'selection_inputs': [
            'out_of_fold_lightgbm_velocity_prior',
            'events',
            'range_meter',
            'attitude',
            'body_rates',
        ],
        'ground_truth_usage': 'evaluation_only_after_candidate_selection',
        'config': {
            'default_sequence_ids': list(DEFAULT_SEQUENCE_IDS),
            'max_sequences': args.max_sequences,
            'timestamps_per_sequence': args.timestamps_per_sequence,
            'residual_camera_z_candidates': list(RESIDUAL_VZ_CANDIDATES),
            'collapse_weights': list(COLLAPSE_WEIGHTS),
            'contraction_margins': list(CONTRACTION_MARGINS),
            'random_seed': RANDOM_SEED,
        },
        'provenance': {
            'oof_path': str(args.oof_npz),
            'oof_sha256': _sha256(args.oof_npz),
            'source_path': str(Path(__file__).resolve()),
            'source_sha256': _sha256(Path(__file__).resolve()),
        },
        'synthetic': _synthetic_audit(),
        'oof_audit': _audit_oof(
            args.dataset_root,
            args.oof_npz,
            args.max_sequences,
            args.timestamps_per_sequence,
        ),
    }
    _atomic_write_json(args.output_json, payload)
    audit = payload['oof_audit']
    summary = {
        'sequence_ids': audit['sequence_ids'],
        'record_count': audit['record_count'],
        'prior_mean_sampled_normalised_error': (
            audit['prior_mean_sampled_normalised_error']
        ),
        'oracle_candidate_headroom': audit['oracle_candidate_headroom'],
        'aggregate_by_collapse_weight': audit['aggregate_by_collapse_weight'],
        'aggregate_by_margin_and_weight': (
            audit['aggregate_by_margin_and_weight']
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'output_json={args.output_json}')


if __name__ == '__main__':
    main()
