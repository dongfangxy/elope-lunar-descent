from __future__ import annotations

import unittest

import numpy as np
import torch

from src.data.io import SequenceData
from src.models.cmax_torch import (
    bilinear_iwe_torch,
    dynamic_smooth_weights,
    gaussian_high_pass_torch,
    optimize_velocity_torch,
    solve_sequence_torch,
    spectral_energy_torch,
    window_to_torch,
    zero_normalized_objective,
)
from src.models.contrast_maximization import (
    PreparedCMaxWindow,
    _bilinear_iwe,
    _gaussian_high_pass,
    prepare_cmax_window,
    spectral_score,
)


def _device() -> torch.device:
    return torch.device("cpu")


def _dtype() -> torch.dtype:
    return torch.float64


class CMaxTorchTest(unittest.TestCase):
    @staticmethod
    def _planar_window() -> PreparedCMaxWindow:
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

    @classmethod
    def _textured_flow_window(cls) -> tuple[PreparedCMaxWindow, np.ndarray]:
        """Window of events moving with a known constant flow (v_true)."""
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
        v_true = np.array([-flow_x, -flow_y, 0.0], dtype=np.float64)
        return prepared, v_true

    @classmethod
    def _tiny_sequence(cls) -> SequenceData:
        event_count = 600
        traj = np.zeros((3, 12), dtype=np.float64)
        traj[:, :6] = np.nan
        return SequenceData(
            sequence_id="synthetic",
            events_x=np.arange(event_count, dtype=np.uint16) % 180 + 10,
            events_y=np.arange(event_count, dtype=np.uint16) * 7 % 180 + 10,
            events_p=np.ones(event_count, dtype=np.int8),
            events_t_sec=np.linspace(-0.1, 0.3, event_count),
            timestamps_sec=np.array([0.0, 0.1, 0.2]),
            traj=traj,
            range_meter=np.array([[0.0, 100.0], [0.2, 90.0]]),
        )

    def _torch_window(self, prepared: PreparedCMaxWindow):
        return window_to_torch(prepared, device=_device(), dtype=_dtype())

    def test_bilinear_iwe_torch_matches_numpy(self) -> None:
        rng = np.random.default_rng(7)
        wx = np.concatenate([rng.uniform(-10.0, 210.0, 5000), np.array([0.0, 199.0])])
        wy = np.concatenate([rng.uniform(-10.0, 210.0, 5000), np.array([199.0, 0.0])])

        numpy_image, numpy_fraction = _bilinear_iwe(wx, wy, size=200)
        torch_image, torch_fraction = bilinear_iwe_torch(
            torch.as_tensor(wx, dtype=_dtype(), device=_device()),
            torch.as_tensor(wy, dtype=_dtype(), device=_device()),
            size=200,
        )
        np.testing.assert_allclose(torch_image.numpy(), numpy_image, atol=1e-6)
        self.assertAlmostEqual(float(torch_fraction), float(numpy_fraction), places=12)

    def test_gaussian_high_pass_torch_matches_numpy(self) -> None:
        numpy_mask = _gaussian_high_pass(200, 30.0)
        torch_mask = gaussian_high_pass_torch(
            200, 30.0, device=_device(), dtype=_dtype()
        )
        np.testing.assert_allclose(torch_mask.numpy(), numpy_mask, atol=1e-12)

    def test_spectral_energy_torch_matches_numpy(self) -> None:
        prepared = self._planar_window()
        window = self._torch_window(prepared)
        velocity = np.array([35.0, -20.0, 5.0], dtype=np.float64)
        high_pass = gaussian_high_pass_torch(200, 30.0, device=_device(), dtype=_dtype())

        numpy_score, numpy_fraction = spectral_score(prepared, velocity)
        torch_score, torch_fraction = spectral_energy_torch(
            window,
            torch.as_tensor(velocity, dtype=_dtype(), device=_device()),
            high_pass=high_pass,
            size=200,
        )
        self.assertAlmostEqual(float(torch_score), float(numpy_score), places=5)
        self.assertAlmostEqual(float(torch_fraction), float(numpy_fraction), places=10)

    def test_zero_normalized_objective_is_zero_at_anchor(self) -> None:
        window = self._torch_window(self._planar_window())
        velocity = np.array([20.0, -10.0, 5.0], dtype=np.float64)
        anchor = torch.as_tensor(velocity, dtype=_dtype(), device=_device())
        high_pass = gaussian_high_pass_torch(200, 30.0, device=_device(), dtype=_dtype())
        v = anchor.clone().requires_grad_(True)
        j_anchor = float(
            spectral_energy_torch(window, anchor, high_pass=high_pass)[0].item()
        )
        objective, _, _ = zero_normalized_objective(
            v,
            window,
            anchor.detach(),
            j_anchor,
            high_pass=high_pass,
            size=200,
        )
        self.assertAlmostEqual(float(objective.item()), 0.0, places=12)

    def test_objective_prefers_higher_spectral_energy(self) -> None:
        prepared, v_true = self._textured_flow_window()
        window = self._torch_window(prepared)
        high_pass = gaussian_high_pass_torch(200, 30.0, device=_device(), dtype=_dtype())
        wrong = np.array([40.0, 40.0, 0.0], dtype=np.float64)

        j_correct = float(
            spectral_energy_torch(
                window,
                torch.as_tensor(v_true, dtype=_dtype(), device=_device()),
                high_pass=high_pass,
            )[0].item()
        )
        j_wrong = float(
            spectral_energy_torch(
                window,
                torch.as_tensor(wrong, dtype=_dtype(), device=_device()),
                high_pass=high_pass,
            )[0].item()
        )
        self.assertGreater(j_correct, j_wrong)

        anchor = torch.as_tensor(wrong, dtype=_dtype(), device=_device())
        j_anchor = float(
            spectral_energy_torch(window, anchor, high_pass=high_pass)[0].item()
        )
        l_correct, _, _ = zero_normalized_objective(
            torch.as_tensor(v_true, dtype=_dtype(), device=_device()),
            window,
            anchor.detach(),
            j_anchor,
            high_pass=high_pass,
        )
        l_wrong, _, _ = zero_normalized_objective(
            anchor.clone(),
            window,
            anchor.detach(),
            j_anchor,
            high_pass=high_pass,
        )
        self.assertLess(float(l_correct.item()), float(l_wrong.item()))

    def test_adam_optimization_increases_spectral_energy(self) -> None:
        prepared, _v_true = self._textured_flow_window()
        window = self._torch_window(prepared)
        seed = np.array([40.0, 40.0, 0.0], dtype=np.float64)

        result = optimize_velocity_torch(
            window,
            seed,
            seed,
            lr=10.0,
            max_iter=100,
            conv_tol=1e-9,
            patience=3,
            lam=0.125,
            eps=0.1,
            cutoff_sigma=30.0,
            dtype=_dtype(),
            device=_device(),
        )
        # The spectral objective is a legitimate optimization target: Adam must
        # raise J and keep gradients finite (no collapse to the anchor).  We do
        # not assert velocity recovery here -- on synthetic textures the
        # spectral gain is not a faithful proxy for velocity error, so a
        # single-window recovery claim would be brittle.
        self.assertGreater(result.j_final, result.j_init)
        self.assertFalse(result.seed_fallback)
        self.assertTrue(np.isfinite(result.v_camera).all())

    def test_velocity_clip_bounds_optimized_velocity(self) -> None:
        prepared, _v_true = self._textured_flow_window()
        window = self._torch_window(prepared)
        seed = np.array([40.0, 40.0, 0.0], dtype=np.float64)

        result = optimize_velocity_torch(
            window,
            seed,
            seed,
            lr=10.0,
            max_iter=60,
            conv_tol=1e-9,
            patience=3,
            lam=0.125,
            eps=0.1,
            velocity_clip=50.0,
            dtype=_dtype(),
            device=_device(),
        )
        self.assertTrue(np.max(np.abs(result.v_camera)) <= 50.0 + 1e-9)

    def test_dynamic_smooth_weights(self) -> None:
        alpha0_small, alpha1_small = dynamic_smooth_weights(0.0, threshold=20.0)
        alpha0_medium, _ = dynamic_smooth_weights(10.0, threshold=20.0)
        alpha0_large, alpha1_large = dynamic_smooth_weights(50.0, threshold=20.0)
        self.assertAlmostEqual(alpha0_small, 0.0, places=12)
        self.assertAlmostEqual(alpha0_large, 0.8, places=12)
        self.assertAlmostEqual(alpha0_small + alpha1_small, 1.0, places=12)
        self.assertAlmostEqual(alpha0_large + alpha1_large, 1.0, places=12)
        self.assertLessEqual(alpha0_small, alpha0_medium)
        self.assertLessEqual(alpha0_medium, alpha0_large)

    def test_solve_sequence_torch_output_is_finite(self) -> None:
        seq = self._tiny_sequence()
        device = _device()
        windows = []
        for index in range(len(seq.timestamps_sec)):
            prepared = prepare_cmax_window(
                seq,
                index,
                min_half_window_sec=0.05,
                max_half_window_sec=0.1,
                min_events=50,
                max_events=200,
            )
            windows.append(window_to_torch(prepared, device=device, dtype=_dtype()))
        seed = np.zeros((len(windows), 3), dtype=np.float64)

        result = solve_sequence_torch(
            windows,
            seed,
            lr=10.0,
            max_iter=10,
            conv_tol=1e-8,
            patience=2,
            lam=0.125,
            eps=0.1,
            dtype=_dtype(),
            device=device,
        )
        self.assertEqual(result["raw_world"].shape, (3, 3))
        self.assertEqual(result["smoothed_world"].shape, (3, 3))
        self.assertTrue(np.all(np.isfinite(result["raw_world"])))
        self.assertTrue(np.all(np.isfinite(result["smoothed_world"])))
        np.testing.assert_array_equal(result["smoothed_world"][0], result["raw_world"][0])

    def test_gradient_is_finite_at_anchor(self) -> None:
        window = self._torch_window(self._planar_window())
        anchor = np.array([25.0, -15.0, 5.0], dtype=np.float64)
        anchor_t = torch.as_tensor(anchor, dtype=_dtype(), device=_device())
        high_pass = gaussian_high_pass_torch(200, 30.0, device=_device(), dtype=_dtype())
        v = anchor_t.clone().requires_grad_(True)
        j_anchor = float(
            spectral_energy_torch(window, anchor_t, high_pass=high_pass)[0].item()
        )
        objective, _, _ = zero_normalized_objective(
            v,
            window,
            anchor_t.detach(),
            j_anchor,
            high_pass=high_pass,
        )
        objective.backward()
        self.assertTrue(torch.isfinite(v.grad).all())


if __name__ == "__main__":
    unittest.main()
