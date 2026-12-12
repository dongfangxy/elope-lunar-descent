from __future__ import annotations

import unittest

import numpy as np

from src.data.io import SequenceData
from src.models.motion_field import _planar_depth, estimate_velocity_sequence


class MotionFieldTest(unittest.TestCase):
    def test_flat_plane_depth_equals_center_range(self) -> None:
        x = np.array([[-50.0, 0.0, 50.0]])
        y = np.zeros_like(x)
        depth = _planar_depth(
            1000.0, np.array([0.0, 0.0, 1.0]), x, y, 173.0
        )
        np.testing.assert_allclose(depth, 1000.0)

    def test_center_ray_depth_equals_range_for_tilted_plane(self) -> None:
        depth = _planar_depth(
            750.0,
            np.array([0.2, -0.1, 0.97]),
            np.array([[0.0]]),
            np.array([[0.0]]),
            173.0,
        )
        self.assertAlmostEqual(float(depth[0, 0]), 750.0)

    def test_empty_event_stream_returns_finite_zero_velocity(self) -> None:
        seq = SequenceData(
            sequence_id="0000",
            events_x=np.array([], dtype=np.uint8),
            events_y=np.array([], dtype=np.uint8),
            events_p=np.array([], dtype=np.bool_),
            events_t_sec=np.array([], dtype=np.float64),
            timestamps_sec=np.array([0.0, 0.1, 0.2]),
            traj=np.zeros((3, 12), dtype=np.float64),
            range_meter=np.array([[0.0, 1000.0], [0.2, 900.0]]),
        )
        velocity = estimate_velocity_sequence(seq)
        self.assertEqual(velocity.shape, (3, 3))
        np.testing.assert_array_equal(velocity, 0.0)


if __name__ == "__main__":
    unittest.main()
