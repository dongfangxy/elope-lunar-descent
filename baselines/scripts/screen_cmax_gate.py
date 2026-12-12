from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


RANDOM_STATE = 42
RESIDUALS = (-30.0, -15.0, 0.0, 15.0, 30.0)
MARGINS = ('0.1', '0.25', '0.5', '1')


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _group_score(errors: np.ndarray, groups: np.ndarray) -> float:
    values = [float(np.mean(errors[groups == group])) for group in np.unique(groups)]
    if not values:
        raise ValueError('at least one group is required')
    return float(np.mean(values))


def _normalise_group_id(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    if isinstance(value, (np.integer, int)):
        return f'{int(value):04d}'
    text = str(value)
    if text.isdigit():
        return text.zfill(4)
    return text


def _load_cached_input_features(
    path: Path,
    records: list[dict],
) -> tuple[np.ndarray, list[str], dict]:
    with np.load(path, allow_pickle=False) as cache:
        if 'x' not in cache.files or 'groups' not in cache.files:
            raise KeyError('feature cache must contain x and groups')
        x = np.asarray(cache['x'], dtype=np.float64)
        groups = np.asarray(cache['groups'])
        metadata = (
            json.loads(str(np.asarray(cache['metadata_json']).item()))
            if 'metadata_json' in cache.files
            else None
        )
    if x.ndim != 2 or groups.shape != (x.shape[0],):
        raise ValueError('cached x/groups have incompatible shapes')
    if not np.all(np.isfinite(x)):
        raise ValueError('cached input features contain non-finite values')
    normalised_groups = np.asarray(
        [_normalise_group_id(value) for value in groups], dtype='U16'
    )
    rows_by_group = {
        group: np.flatnonzero(normalised_groups == group)
        for group in np.unique(normalised_groups)
    }
    aligned = []
    for record in records:
        sequence_id = str(record['sequence_id'])
        if sequence_id not in rows_by_group:
            raise ValueError(f'cache has no rows for sequence {sequence_id}')
        trajectory_index = int(record['trajectory_index'])
        sequence_rows = rows_by_group[sequence_id]
        if trajectory_index < 0 or trajectory_index >= sequence_rows.size:
            raise ValueError(
                f'cache index out of range for {sequence_id}: {trajectory_index}'
            )
        cached = x[sequence_rows[trajectory_index]]
        prior = np.asarray(record['prior_world'], dtype=np.float64)
        if x.shape[1] >= 71:
            motion = cached[68:71]
            disagreement = prior - motion
        else:
            disagreement = np.zeros(3, dtype=np.float64)
        aligned.append(
            np.concatenate((cached, disagreement, [np.linalg.norm(disagreement)]))
        )
    names = [f'cached_input_{index:03d}' for index in range(x.shape[1])]
    names.extend(
        [
            'prior_minus_motion_x',
            'prior_minus_motion_y',
            'prior_minus_motion_z',
            'prior_minus_motion_norm',
        ]
    )
    return (
        np.asarray(aligned, dtype=np.float64),
        names,
        {
            'path': str(path),
            'sha256': _sha256(path),
            'cached_feature_count': int(x.shape[1]),
            'metadata': metadata,
            'target_arrays_read': False,
        },
    )


def _candidate_map(record: dict) -> dict[float, dict]:
    candidates = {
        float(row['residual_camera_z']): row
        for row in record['candidate_diagnostics']
    }
    if set(candidates) != set(RESIDUALS):
        raise ValueError('each record must contain the five configured residuals')
    return candidates


def _landscape_features(record: dict) -> tuple[list[float], list[str]]:
    candidates = _candidate_map(record)
    base = candidates[0.0]
    prior_world = np.asarray(record['prior_world'], dtype=np.float64)
    prior_camera = np.asarray(base['velocity_camera'], dtype=np.float64)
    values = [
        np.log1p(float(record['raw_event_count'])),
        np.log1p(float(record['used_event_count'])),
        float(record['used_event_count']) / max(float(record['raw_event_count']), 1.0),
        *prior_world.tolist(),
        float(np.linalg.norm(prior_world)),
        *prior_camera.tolist(),
        float(np.linalg.norm(prior_camera)),
    ]
    names = [
        'log_raw_event_count',
        'log_used_event_count',
        'event_retention',
        'prior_world_x',
        'prior_world_y',
        'prior_world_z',
        'prior_world_norm',
        'prior_camera_x',
        'prior_camera_y',
        'prior_camera_z',
        'prior_camera_norm',
    ]
    base_score = float(base['spectral_score'])
    base_valid = float(base['valid_fraction'])
    for residual in RESIDUALS:
        candidate = candidates[residual]
        jacobian = candidate['jacobian']
        prefix = f'r{residual:g}'
        values.extend(
            [
                float(candidate['spectral_score']),
                float(candidate['spectral_score']) - base_score,
                float(candidate['valid_fraction']),
                float(candidate['valid_fraction']) - base_valid,
                float(jacobian['min_determinant']),
                float(jacobian['p05_determinant']),
                float(jacobian['median_determinant']),
                float(jacobian['min_absolute_determinant']),
                float(jacobian['contraction_fraction']),
                float(jacobian['fold_fraction']),
            ]
        )
        names.extend(
            [
                f'{prefix}_spectral',
                f'{prefix}_spectral_gain',
                f'{prefix}_valid_fraction',
                f'{prefix}_valid_gain',
                f'{prefix}_min_det',
                f'{prefix}_p05_det',
                f'{prefix}_median_det',
                f'{prefix}_min_abs_det',
                f'{prefix}_contraction_fraction',
                f'{prefix}_fold_fraction',
            ]
        )
        for margin in MARGINS:
            values.append(
                float(candidate['collapse_penalties_by_margin'][margin])
            )
            names.append(f'{prefix}_penalty_margin_{margin}')
    return values, names


def _config_features(
    record: dict,
    config_key: str,
) -> tuple[list[float], list[str]]:
    values, names = _landscape_features(record)
    selection = record['selections_by_margin_and_weight'][config_key]
    candidates = _candidate_map(record)
    selected_residual = float(selection['residual_camera_z'])
    selected_candidate = candidates[selected_residual]
    base = candidates[0.0]
    margin = f'{float(selection["contraction_margin"]):g}'
    weight = float(selection['collapse_weight'])
    objectives = sorted(
        (
            float(candidate['spectral_score'])
            - weight * float(candidate['collapse_penalties_by_margin'][margin])
        )
        for candidate in candidates.values()
    )
    objective_gap = objectives[-1] - objectives[-2]
    values.extend(
        [
            selected_residual,
            abs(selected_residual),
            float(selection['spectral_score']) - float(base['spectral_score']),
            float(selection['valid_fraction']) - float(base['valid_fraction']),
            float(selection['collapse_penalty']),
            float(selection['objective']),
            objective_gap,
            float(selected_candidate['jacobian']['min_determinant']),
        ]
    )
    names.extend(
        [
            'selected_residual_z',
            'selected_abs_residual_z',
            'selected_spectral_gain',
            'selected_valid_gain',
            'selected_collapse_penalty',
            'selected_objective',
            'selected_objective_gap',
            'selected_min_determinant',
        ]
    )
    return values, names


def _validate_matrix(matrix: np.ndarray, names: list[str]) -> None:
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError('feature matrix and names are inconsistent')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('gate features contain non-finite values')
    if any('evaluation_only' in name or 'truth' in name for name in names):
        raise ValueError('evaluation-only data must not enter gate features')


def _fold_details(splitter: GroupKFold, x: np.ndarray, groups: np.ndarray) -> list[dict]:
    details = []
    placeholder = np.zeros(x.shape[0], dtype=np.float64)
    for fold, (train_index, valid_index) in enumerate(
        splitter.split(x, placeholder, groups=groups), start=1
    ):
        details.append(
            {
                'fold': fold,
                'train_sequence_ids': sorted(np.unique(groups[train_index]).tolist()),
                'valid_sequence_ids': sorted(np.unique(groups[valid_index]).tolist()),
            }
        )
    return details


def _benefit_gate_oof(
    x: np.ndarray,
    benefit: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    n_splits: int,
) -> np.ndarray:
    prediction = np.full(benefit.shape, np.nan, dtype=np.float64)
    splitter = GroupKFold(n_splits=n_splits)
    for train_index, valid_index in splitter.split(x, benefit, groups=groups):
        if model_name == 'ridge':
            model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=10.0),
            )
        elif model_name == 'hgb':
            model = HistGradientBoostingRegressor(
                loss='squared_error',
                learning_rate=0.05,
                max_iter=100,
                max_leaf_nodes=7,
                min_samples_leaf=20,
                l2_regularization=5.0,
                random_state=RANDOM_STATE,
            )
        else:
            raise ValueError(f'unknown gate model: {model_name}')
        model.fit(x[train_index], benefit[train_index])
        prediction[valid_index] = model.predict(x[valid_index])
    if not np.all(np.isfinite(prediction)):
        raise RuntimeError('benefit gate OOF prediction is incomplete')
    return prediction


def _multiclass_oof(
    x: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray]:
    predicted = np.full(labels.shape, np.nan, dtype=np.float64)
    confidence = np.full(labels.shape, np.nan, dtype=np.float64)
    splitter = GroupKFold(n_splits=n_splits)
    for train_index, valid_index in splitter.split(x, labels, groups=groups):
        train_labels = labels[train_index]
        unique = np.unique(train_labels)
        if unique.size == 1:
            predicted[valid_index] = unique[0]
            confidence[valid_index] = 1.0
            continue
        model = HistGradientBoostingClassifier(
            loss='log_loss',
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=7,
            min_samples_leaf=20,
            l2_regularization=5.0,
            random_state=RANDOM_STATE,
        )
        model.fit(x[train_index], train_labels)
        probabilities = model.predict_proba(x[valid_index])
        best = np.argmax(probabilities, axis=1)
        predicted[valid_index] = model.classes_[best]
        confidence[valid_index] = probabilities[np.arange(best.size), best]
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(confidence)):
        raise RuntimeError('multiclass OOF prediction is incomplete')
    return predicted, confidence


def _error_for_residuals(records: list[dict], residuals: np.ndarray) -> np.ndarray:
    errors = np.empty(len(records), dtype=np.float64)
    for index, (record, residual) in enumerate(zip(records, residuals, strict=True)):
        candidate = _candidate_map(record)[float(residual)]
        errors[index] = candidate['evaluation_only_normalised_error']
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Screen sequence-grouped ML gates for CMax residual candidates.'
    )
    parser.add_argument('--audit-json', type=Path, required=True)
    parser.add_argument('--feature-cache', type=Path)
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--output-json', type=Path, required=True)
    args = parser.parse_args()
    if not args.audit_json.is_file():
        raise FileNotFoundError(args.audit_json)
    payload = json.loads(args.audit_json.read_text(encoding='utf-8'))
    records = payload['oof_audit']['records']
    if not records:
        raise ValueError('audit contains no records')
    groups = np.asarray([record['sequence_id'] for record in records])
    unique_groups = np.unique(groups)
    if args.n_splits < 2 or args.n_splits > unique_groups.size:
        raise ValueError('n_splits must be between 2 and sequence count')

    landscape_rows = []
    landscape_names = None
    for record in records:
        values, names = _landscape_features(record)
        if landscape_names is None:
            landscape_names = names
        elif names != landscape_names:
            raise ValueError('landscape feature names differ across records')
        landscape_rows.append(values)
    x_landscape = np.asarray(landscape_rows, dtype=np.float64)
    assert landscape_names is not None
    feature_cache_info = None
    cached_input = None
    cached_input_names = []
    if args.feature_cache is not None:
        if not args.feature_cache.is_file():
            raise FileNotFoundError(args.feature_cache)
        cached_input, cached_input_names, feature_cache_info = (
            _load_cached_input_features(args.feature_cache, records)
        )
        x_landscape = np.hstack((x_landscape, cached_input))
        landscape_names = landscape_names + cached_input_names
    _validate_matrix(x_landscape, landscape_names)

    prior_errors = np.asarray(
        [record['prior_evaluation_only_normalised_error'] for record in records],
        dtype=np.float64,
    )
    config_keys = sorted(records[0]['selections_by_margin_and_weight'])
    gate_results = []
    for config_key in config_keys:
        feature_rows = []
        feature_names = None
        selected_errors = []
        selected_residuals = []
        for record in records:
            values, names = _config_features(record, config_key)
            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                raise ValueError('config feature names differ across records')
            feature_rows.append(values)
            selection = record['selections_by_margin_and_weight'][config_key]
            selected_errors.append(selection['evaluation_only_normalised_error'])
            selected_residuals.append(selection['residual_camera_z'])
        x = np.asarray(feature_rows, dtype=np.float64)
        assert feature_names is not None
        if cached_input is not None:
            x = np.hstack((x, cached_input))
            feature_names = feature_names + cached_input_names
        _validate_matrix(x, feature_names)
        selected_errors_array = np.asarray(selected_errors, dtype=np.float64)
        selected_residuals_array = np.asarray(selected_residuals, dtype=np.float64)
        benefit = prior_errors - selected_errors_array
        for model_name in ('ridge', 'hgb'):
            predicted_benefit = _benefit_gate_oof(
                x, benefit, groups, model_name, args.n_splits
            )
            apply_gate = predicted_benefit > 0.0
            gated_errors = np.where(apply_gate, selected_errors_array, prior_errors)
            gate_results.append(
                {
                    'config': config_key,
                    'model': model_name,
                    'oof_group_score': _group_score(gated_errors, groups),
                    'relative_change_vs_prior': (
                        _group_score(gated_errors, groups)
                        / _group_score(prior_errors, groups)
                        - 1.0
                    ),
                    'applied_count': int(np.count_nonzero(apply_gate)),
                    'candidate_nonzero_count': int(
                        np.count_nonzero(selected_residuals_array)
                    ),
                    'candidate_only_score': _group_score(
                        selected_errors_array, groups
                    ),
                    'oracle_gate_score': _group_score(
                        np.minimum(prior_errors, selected_errors_array), groups
                    ),
                }
            )

    oracle_residuals = []
    for record in records:
        candidates = _candidate_map(record)
        oracle = min(
            candidates.values(),
            key=lambda row: (
                row['evaluation_only_normalised_error'],
                abs(float(row['residual_camera_z'])),
                float(row['residual_camera_z']),
            ),
        )
        oracle_residuals.append(float(oracle['residual_camera_z']))
    oracle_residuals_array = np.asarray(oracle_residuals, dtype=np.float64)
    predicted_residuals, residual_confidence = _multiclass_oof(
        x_landscape,
        oracle_residuals_array,
        groups,
        args.n_splits,
    )
    multiclass_errors = _error_for_residuals(records, predicted_residuals)
    conservative_residuals = np.where(
        residual_confidence >= 0.5, predicted_residuals, 0.0
    )
    conservative_errors = _error_for_residuals(records, conservative_residuals)

    prior_score = _group_score(prior_errors, groups)
    result = {
        'schema_version': 1,
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'screening_only_not_strict_stacking',
        'leakage_boundary': (
            'Gate folds are sequence-grouped, but the imported base OOF priors were '
            'not regenerated inside each gate outer fold. Results may be optimistic '
            'and cannot be reported as strict nested OOF.'
        ),
        'sample_count': len(records),
        'sequence_count': int(unique_groups.size),
        'prior_group_score': prior_score,
        'audit': {
            'path': str(args.audit_json),
            'sha256': _sha256(args.audit_json),
            'ground_truth_usage': payload.get('ground_truth_usage'),
        },
        'feature_cache': feature_cache_info,
        'feature_audit': {
            'landscape_feature_count': len(landscape_names),
            'landscape_feature_names': landscape_names,
            'config_feature_count': len(feature_names),
            'forbidden_feature_substrings': ['evaluation_only', 'truth'],
        },
        'folds': _fold_details(
            GroupKFold(n_splits=args.n_splits), x_landscape, groups
        ),
        'benefit_gate_results': sorted(
            gate_results,
            key=lambda row: (row['oof_group_score'], row['config'], row['model']),
        ),
        'multiclass_residual_selector': {
            'unrestricted_group_score': _group_score(multiclass_errors, groups),
            'unrestricted_relative_change_vs_prior': (
                _group_score(multiclass_errors, groups) / prior_score - 1.0
            ),
            'unrestricted_nonzero_count': int(
                np.count_nonzero(predicted_residuals)
            ),
            'conservative_probability_threshold': 0.5,
            'conservative_group_score': _group_score(
                conservative_errors, groups
            ),
            'conservative_relative_change_vs_prior': (
                _group_score(conservative_errors, groups) / prior_score - 1.0
            ),
            'conservative_nonzero_count': int(
                np.count_nonzero(conservative_residuals)
            ),
            'oracle_group_score': _group_score(
                _error_for_residuals(records, oracle_residuals_array), groups
            ),
        },
        'models': {
            'ridge': {'alpha': 10.0, 'standard_scaler': True},
            'hgb_regressor': {
                'learning_rate': 0.05,
                'max_iter': 100,
                'max_leaf_nodes': 7,
                'min_samples_leaf': 20,
                'l2_regularization': 5.0,
                'random_state': RANDOM_STATE,
            },
            'hgb_classifier': {
                'learning_rate': 0.05,
                'max_iter': 150,
                'max_leaf_nodes': 7,
                'min_samples_leaf': 20,
                'l2_regularization': 5.0,
                'random_state': RANDOM_STATE,
            },
        },
        'source_sha256': _sha256(Path(__file__).resolve()),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_json.with_suffix(args.output_json.suffix + '.tmp')
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    temporary.replace(args.output_json)
    print(
        json.dumps(
            {
                'prior_group_score': prior_score,
                'best_benefit_gate': result['benefit_gate_results'][0],
                'multiclass_residual_selector': result[
                    'multiclass_residual_selector'
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f'output_json={args.output_json}')


if __name__ == '__main__':
    main()
