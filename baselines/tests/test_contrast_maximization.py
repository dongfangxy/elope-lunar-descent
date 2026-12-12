from __future__ import annotations

import unittest

import numpy as np

from src.data.io import SequenceData
from src.models.contrast_maximization import (
    PreparedCMaxWindow,
    build_adaptive_spectral_cmax_features,
    regularized_spectral_score,
    select_adaptive_event_window,
    spectral_score,
    warp_jacobian_diagnostics,
)


class ContrastMaximizationTest(unittest.TestCase):
    @staticmethod
    def _fixed_seed_planar_window() -> PreparedCMaxWindow:
        rng = np.random.default_rng(20260810)
        event_count = 2048
        ex = rng.uniform(20.0, 179.0, event_count)
        ey = rng.uniform(20.0, 179.0, event_count)
        dt = rng.uniform(-0.1, 0.1, event_count)
        focal = 173.0
        return PreparedCMaxWindow(
            ex=ex,
            ey=ey,
            dt=dt,
            xc=ex - 99.5,
            yc=ey - 99.5,
            depth=np.full(event_count, 100.0),
            rotational_u=np.zeros(event_count),
            rotational_v=np.zeros(event_count),
            camera_to_world=np.eye(3),
            focal=focal,
            half_window_sec=0.1,
            raw_event_count=event_count,
            used_event_count=event_count,
            plane_normal_camera=np.array([0.0, 0.0, 1.0]),
            range_center=100.0,
            body_rates=np.zeros(3),
        )

    def test_adaptive_window_is_deterministic_and_caps_dense_events(self) -> None:
        events_t = np.linspace(-0.2, 0.2, 20001)
        first = select_adaptive_event_window(
            events_t, 0.0, min_events=100, max_events=200
        )
        second = select_adaptive_event_window(
            events_t, 0.0, min_events=100, max_events=200
        )

        self.assertEqual(first.half_window_sec, 0.1)
        self.assertGreater(first.raw_event_count, 200)
        self.assertEqual(first.used_event_count, 200)
        self.assertTrue(np.all(first.indices[1:] > first.indices[:-1]))
        np.testing.assert_array_equal(first.indices, second.indices)

    def test_adaptive_window_expands_and_retains_unavoidably_sparse_data(self) -> None:
        events_t = np.linspace(-0.4, 0.4, 100)
        selected = select_adaptive_event_window(
            events_t, 0.0, min_events=200, max_events=300
        )

        self.assertEqual(selected.half_window_sec, 0.5)
        self.assertEqual(selected.raw_event_count, 100)
        self.assertEqual(selected.used_event_count, 100)

    def test_adaptive_window_finds_shortest_supported_interval(self) -> None:
        events_t = np.linspace(-0.5, 0.5, 10001)
        selected = select_adaptive_event_window(
            events_t, 0.0, min_events=4000, max_events=5000
        )

        self.assertGreaterEqual(selected.raw_event_count, 4000)
        self.assertGreater(selected.half_window_sec, 0.19)
        self.assertLess(selected.half_window_sec, 0.21)

    def test_frequency_score_prefers_the_correct_constant_flow(self) -> None:
        time_offsets = np.linspace(-0.08, 0.08, 17)
        base_x = np.concatenate(
            [np.full(80, 70.0), np.linspace(70.0, 130.0, 80)]
        )
        base_y = np.concatenate(
            [np.linspace(60.0, 140.0, 80), np.full(80, 110.0)]
        )
        dt = np.repeat(time_offsets, base_x.size)
        flow_x = 24.0
        flow_y = -12.0
        ex = np.tile(base_x, time_offsets.size) + flow_x * dt
        ey = np.tile(base_y, time_offsets.size) + flow_y * dt
        focal = 173.0
        prepared = PreparedCMaxWindow(
            ex=ex,
            ey=ey,
            dt=dt,
            xc=ex - 99.5,
            yc=ey - 99.5,
            depth=np.full(ex.shape, focal),
            rotational_u=np.zeros(ex.shape),
            rotational_v=np.zeros(ex.shape),
            camera_to_world=np.eye(3),
            focal=focal,
            half_window_sec=0.1,
            raw_event_count=ex.size,
            used_event_count=ex.size,
        )

        correct, _ = spectral_score(
            prepared, np.array([-flow_x, -flow_y, 0.0])
        )
        stationary, _ = spectral_score(prepared, np.zeros(3))

        self.assertGreater(correct, stationary)

    def test_jacobian_diagnostics_are_neutral_for_image_translation(self) -> None:
        prepared = self._fixed_seed_planar_window()

        diagnostics = warp_jacobian_diagnostics(
            prepared,
            np.array([35.0, -20.0, 0.0]),
            grid_size=11,
            time_samples=7,
        )

        self.assertAlmostEqual(diagnostics.min_determinant, 1.0, places=12)
        self.assertAlmostEqual(diagnostics.max_determinant, 1.0, places=12)
        self.assertAlmostEqual(diagnostics.mean_penalty, 0.0, places=12)
        self.assertEqual(diagnostics.contraction_fraction, 0.0)
        self.assertEqual(diagnostics.fold_fraction, 0.0)

    def test_jacobian_regularizer_penalizes_strong_area_contraction(self) -> None:
        prepared = self._fixed_seed_planar_window()
        safe = warp_jacobian_diagnostics(prepared, np.zeros(3))
        collapsing_velocity = np.array([0.0, 0.0, 950.0])
        collapsing = warp_jacobian_diagnostics(
            prepared, collapsing_velocity, grid_size=11, time_samples=9
        )
        evaluation = regularized_spectral_score(
            prepared,
            collapsing_velocity,
            collapse_weight=0.2,
            jacobian_grid_size=11,
            jacobian_time_samples=9,
        )

        self.assertAlmostEqual(safe.min_determinant, 1.0, places=12)
        self.assertEqual(safe.mean_penalty, 0.0)
        self.assertLess(collapsing.min_determinant, 0.01)
        self.assertGreater(collapsing.contraction_fraction, 0.0)
        self.assertGreater(collapsing.mean_penalty, 0.0)
        self.assertAlmostEqual(
            evaluation.objective,
            evaluation.spectral_score - 0.2 * evaluation.collapse_penalty,
            places=14,
        )
        self.assertLess(evaluation.objective, evaluation.spectral_score)

    def test_continuous_jacobian_check_detects_missed_singularity(self) -> None:
        prepared = self._fixed_seed_planar_window()

        diagnostics = warp_jacobian_diagnostics(
            prepared,
            np.array([0.0, 0.0, 1200.0]),
            grid_size=9,
            time_samples=4,
        )

        self.assertEqual(diagnostics.min_absolute_determinant, 0.0)
        self.assertGreater(diagnostics.fold_fraction, 0.99)
        self.assertGreater(diagnostics.mean_penalty, 0.0)

    def test_sequence_features_are_finite_and_ignore_target_columns(self) -> None:
        event_count = 600
        traj = np.zeros((3, 12), dtype=np.float64)
        traj[:, :6] = np.nan
        seq = SequenceData(
            sequence_id="synthetic",
            events_x=np.arange(event_count, dtype=np.uint16) % 180 + 10,
            events_y=np.arange(event_count, dtype=np.uint16) * 7 % 180 + 10,
            events_p=np.ones(event_count, dtype=np.int8),
            events_t_sec=np.linspace(-0.1, 0.3, event_count),
            timestamps_sec=np.array([0.0, 0.1, 0.2]),
            traj=traj,
            range_meter=np.array([[0.0, 100.0], [0.2, 90.0]]),
        )
        initial = np.zeros((3, 3), dtype=np.float64)

        features = build_adaptive_spectral_cmax_features(
            seq,
            initial,
            min_half_window_sec=0.05,
            max_half_window_sec=0.1,
            min_events=100,
            max_events=200,
        )

        self.assertEqual(features.shape, (3, 21))
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
