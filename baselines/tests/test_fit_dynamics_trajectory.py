"""Synthetic checks for the low-dimensional dynamics trajectory fit.

The fit must recover an exactly generated trajectory (a = g z_hat + alpha b3)
from noiseless observations, which pins down the integration, the sign
conventions and the Bayesian model averaging over (tc, s).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPEC = importlib.util.spec_from_file_location(
    "fit_dynamics_trajectory", ROOT / "scripts" / "fit_dynamics_trajectory.py"
)
FIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIT)


def _synthetic(tc: float = 17.0, a0: float = -5.5, a1: float = -0.02):
    """Exact trajectory of the assumed model family."""
    t = np.linspace(0.0, 45.0, 120)
    tilt = 0.5 * np.sin(0.05 * t) + 0.2
    b3 = np.column_stack(
        [np.sin(tilt) * np.cos(0.02 * t), np.sin(tilt) * np.sin(0.02 * t), np.cos(tilt)]
    )
    alpha = np.where(t >= tc, a0 + a1 * (t - tc), 0.0)
    v0 = np.array([40.0, -25.0, 55.0])
    v = np.zeros((len(t), 3))
    v[:, 2] = FIT.G_MOON * t
    v = v + v0 + FIT.cumtrapz(alpha[:, None] * b3, t)
    h = 2500.0 - FIT.cumtrapz(v[:, 2], t)
    return t, b3, v, h, tc


class DynamicsFitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tc_grid = np.arange(0.0, 71.0, 1.0)
        self.s_grid = np.arange(0.55, 1.46, 0.05)

    def _fit(self, obs: np.ndarray, h_obs: np.ndarray, t, b3):
        return FIT.fit_sequence(
            t,
            b3,
            h_obs,
            obs,
            w_alt=1.0,
            temp=16.0,
            prior_s=0.1,
            ramp=True,
            tc_grid=self.tc_grid,
            s_grid=self.s_grid,
        )

    def test_recovers_noiseless_trajectory(self) -> None:
        t, b3, v_true, h_true, tc = _synthetic()
        v_fit, diag = self._fit(v_true, h_true, t, b3)
        self.assertLess(float(np.max(np.abs(v_fit - v_true))), 1e-3)
        self.assertAlmostEqual(diag["tc_map"], tc, delta=1.0)
        self.assertAlmostEqual(diag["s_map"], 1.0, delta=0.051)

    def test_recovers_observation_scale_bias(self) -> None:
        t, b3, v_true, h_true, _ = _synthetic()
        v_fit, diag = self._fit(0.8 * v_true, h_true, t, b3)
        self.assertLess(float(np.max(np.abs(v_fit - v_true))), 1e-2)
        self.assertAlmostEqual(diag["s_map"], 0.8, delta=0.051)

    def test_metric_matches_official_definition(self) -> None:
        v_true = np.array([[10.0, 0.0, 0.0], [0.0, 20.0, 0.0]])
        v_est = np.array([[11.0, 0.0, 0.0], [0.0, 22.0, 0.0]])
        altitude = np.array([100.0, 200.0])
        expected = (1.0 / 100.0 + 2.0 / 200.0) / 2.0
        self.assertAlmostEqual(FIT.metric(v_est, v_true, altitude), expected, places=12)


class EventQualityTest(unittest.TestCase):
    def _seq(self, events: np.ndarray, timestamps: np.ndarray):
        class _S:
            pass

        seq = _S()
        seq.events_t_sec = events
        seq.timestamps_sec = timestamps
        return seq

    def test_zero_events_gives_zero_quality(self) -> None:
        seq = self._seq(np.array([10.0, 11.0]), np.array([0.0, 1.0]))
        q = FIT.event_quality(seq, 0.5, 3000.0)
        self.assertTrue(np.allclose(q, 0.0))

    def test_dense_events_saturate_at_one(self) -> None:
        events = np.linspace(0.0, 1.0, 20000)
        seq = self._seq(events, np.array([0.5, 1.0]))
        q = FIT.event_quality(seq, 0.5, 3000.0)
        self.assertTrue(np.allclose(q, 1.0))

    def test_fusion_weight_endpoints(self) -> None:
        w_lo, gamma = 0.5, 8.0
        for q, expected in ((0.0, 1.0), (1.0, 1.0 - w_lo)):
            weight = 1.0 - w_lo * q**gamma
            self.assertAlmostEqual(float(weight), expected, places=12)


if __name__ == "__main__":
    unittest.main()
