from __future__ import annotations

from dataclasses import replace
import unittest

import cv2
import numpy as np

from src.data.io import SequenceData
from src.features.window_features import (
    _attitude_corrected_altitude,
    build_adaptive_spectral_confidence_features_for_sequence,
    build_adaptive_spectral_features_for_sequence,
    build_features_for_sequence,
    build_motion_timesurface_features_for_sequence,
    build_timesurface_features_for_sequence,
)


class WindowFeaturesTest(unittest.TestCase):
    def setUp(self) -> None:
        traj = np.zeros((2, 12), dtype=np.float64)
        traj[0, 6:12] = np.arange(6, dtype=np.float64)
        traj[1, 6:12] = np.arange(10, 16, dtype=np.float64)
        self.sequence = SequenceData(
            sequence_id="synthetic",
            events_x=np.array([10, 20, 30, 40, 50], dtype=np.uint16),
            events_y=np.array([15, 25, 35, 45, 55], dtype=np.uint16),
            events_p=np.array([1, 0, 1, 0, 1], dtype=np.int8),
            events_t_sec=np.array([0.8, 1.0, 1.5, 1.999, 2.0]),
            timestamps_sec=np.array([1.0, 2.0]),
            traj=traj,
            range_meter=np.array([[0.5, 100.0], [1.5, 90.0]]),
        )

    def test_half_open_window_boundaries_and_feature_layout(self) -> None:
        features = build_features_for_sequence(self.sequence, window_sec=1.0)

        self.assertEqual(features.shape, (2, 37))
        np.testing.assert_allclose(features[:, 0], [1.0, 3.0])
        np.testing.assert_allclose(features[:, 1], [1.0, 1.0])
        np.testing.assert_allclose(features[:, 2], [0.0, 2.0])
        np.testing.assert_allclose(features[:, 3], [1.0, -1.0 / 3.0])
        np.testing.assert_allclose(features[:, 12], [1.0, 3.0])
        np.testing.assert_allclose(features[:, 13:15], [[100.0, 0.5], [90.0, 1.5]])
        np.testing.assert_allclose(features[0, 15:21], np.arange(6))
        np.testing.assert_allclose(features[1, 15:21], np.arange(10, 16))
        np.testing.assert_allclose(features[:, 21:37].sum(axis=1), [1.0, 1.0])

    def test_non_positive_window_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_sec"):
            build_features_for_sequence(self.sequence, window_sec=0.0)

    def test_timesurface_features_shape_and_finite(self) -> None:
        features = build_timesurface_features_for_sequence(self.sequence)
        # 37 baseline + 29 flow-statistic + 2 phase-shift velocity dims
        self.assertEqual(features.shape, (2, 68))
        self.assertTrue(np.isfinite(features).all())

    def test_timesurface_rejects_bad_tau(self) -> None:
        with self.assertRaisesRegex(ValueError, "tau"):
            build_timesurface_features_for_sequence(self.sequence, tau=0.0)

    def test_motion_timesurface_features_shape_and_finite(self) -> None:
        features = build_motion_timesurface_features_for_sequence(self.sequence)
        self.assertEqual(features.shape, (2, 71))
        self.assertTrue(np.isfinite(features).all())

    def test_adaptive_spectral_features_shape_and_finite(self) -> None:
        features = build_adaptive_spectral_features_for_sequence(self.sequence)
        self.assertEqual(features.shape, (2, 92))
        self.assertTrue(np.isfinite(features).all())

    def test_adaptive_spectral_confidence_shape_gate_and_finite(self) -> None:
        features = build_adaptive_spectral_confidence_features_for_sequence(
            self.sequence
        )
        self.assertEqual(features.shape, (2, 100))
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(np.all((features[:, -1] >= 0.0) & (features[:, -1] <= 1.0)))

    def test_motion_timesurface_rejects_bad_cap(self) -> None:
        with self.assertRaisesRegex(ValueError, "motion_cap"):
            build_motion_timesurface_features_for_sequence(
                self.sequence, motion_cap=0.0
            )

    def test_attitude_corrected_altitude_uses_slant_range_geometry(self) -> None:
        traj = np.zeros((2, 12), dtype=np.float64)
        traj[:, 6] = np.deg2rad(60.0)
        sequence = replace(self.sequence, traj=traj)

        altitude = _attitude_corrected_altitude(sequence)

        np.testing.assert_allclose(altitude, [47.5, 45.0], atol=1e-12)

    def test_timesurface_does_not_read_masked_target_columns(self) -> None:
        previous_threads = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, previous_threads)
        cv2.setNumThreads(1)

        rng = np.random.default_rng(42)
        x = rng.integers(0, 199, size=600, dtype=np.uint16)
        y = rng.integers(0, 199, size=600, dtype=np.uint16)
        events_x = np.concatenate([x, x])
        events_y = np.concatenate([y, y])
        events_t = np.concatenate(
            [
                np.linspace(0.051, 0.099, 600),
                np.linspace(0.101, 0.149, 600),
            ]
        )
        traj = np.zeros((3, 12), dtype=np.float64)
        traj[:, :6] = np.nan
        masked = SequenceData(
            sequence_id="masked",
            events_x=events_x,
            events_y=events_y,
            events_p=np.ones(1200, dtype=np.int8),
            events_t_sec=events_t,
            timestamps_sec=np.array([0.0, 0.1, 0.2]),
            traj=traj,
            range_meter=np.array([[0.0, 100.0], [0.2, 90.0]]),
        )
        arbitrary_targets = traj.copy()
        arbitrary_targets[:, :6] = 12345.0

        masked_features = build_timesurface_features_for_sequence(masked)
        arbitrary_features = build_timesurface_features_for_sequence(
            replace(masked, traj=arbitrary_targets)
        )
        masked_motion_features = build_motion_timesurface_features_for_sequence(masked)
        arbitrary_motion_features = build_motion_timesurface_features_for_sequence(
            replace(masked, traj=arbitrary_targets)
        )
        masked_spectral_features = build_adaptive_spectral_features_for_sequence(masked)
        arbitrary_spectral_features = build_adaptive_spectral_features_for_sequence(
            replace(masked, traj=arbitrary_targets)
        )
        masked_confidence_features = (
            build_adaptive_spectral_confidence_features_for_sequence(masked)
        )
        arbitrary_confidence_features = (
            build_adaptive_spectral_confidence_features_for_sequence(
                replace(masked, traj=arbitrary_targets)
            )
        )

        self.assertTrue(np.isfinite(masked_features).all())
        np.testing.assert_allclose(masked_features, arbitrary_features)
        self.assertTrue(np.isfinite(masked_motion_features).all())
        np.testing.assert_allclose(masked_motion_features, arbitrary_motion_features)
        self.assertTrue(np.isfinite(masked_spectral_features).all())
        np.testing.assert_allclose(
            masked_spectral_features, arbitrary_spectral_features, atol=1e-9
        )
        self.assertTrue(np.isfinite(masked_confidence_features).all())
        # The confidence block rescales float32 OpenCV/FFT CMax curvature.
        # Identical visible inputs can therefore differ by about 2.5e-8 across
        # calls even with one OpenCV thread; this is numerical noise, not use
        # of the masked target columns.
        np.testing.assert_allclose(
            masked_confidence_features,
            arbitrary_confidence_features,
            rtol=0.0,
            atol=1e-7,
        )


if __name__ == "__main__":
    unittest.main()
