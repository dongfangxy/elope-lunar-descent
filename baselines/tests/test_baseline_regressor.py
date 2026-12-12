from __future__ import annotations

import unittest

import numpy as np

from src.models.baseline_regressor import BaselineRegressor, BaselineRegressorConfig


class BaselineRegressorTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(80, 5))
        self.y = np.column_stack(
            (
                2.0 * self.x[:, 0] - self.x[:, 1],
                self.x[:, 2] + 0.5 * self.x[:, 3],
                -self.x[:, 4],
            )
        )

    def test_hist_gradient_boosting_predicts_finite_three_axis_output(self) -> None:
        cfg = BaselineRegressorConfig(
            model_type="hist_gradient_boosting",
            hgb_max_iter=20,
            hgb_max_leaf_nodes=7,
            hgb_min_samples_leaf=5,
        )
        pred = BaselineRegressor(cfg).fit(self.x, self.y).predict(self.x[:6])
        self.assertEqual(pred.shape, (6, 3))
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_hgb_normalizes_sample_weight_scale(self) -> None:
        cfg = BaselineRegressorConfig(
            model_type="hist_gradient_boosting",
            hgb_max_iter=20,
            hgb_max_leaf_nodes=7,
            hgb_min_samples_leaf=5,
        )
        weights = np.linspace(0.1, 2.0, self.x.shape[0])
        pred_a = BaselineRegressor(cfg).fit(self.x, self.y, weights).predict(self.x)
        pred_b = BaselineRegressor(cfg).fit(self.x, self.y, weights * 1e-20).predict(self.x)
        np.testing.assert_allclose(pred_a, pred_b, rtol=1e-12, atol=1e-12)

    def test_lightgbm_is_deterministic_with_finite_three_axis_output(self) -> None:
        cfg = BaselineRegressorConfig(
            model_type="lightgbm",
            n_estimators=20,
            n_jobs=1,
            lgbm_num_leaves=7,
            lgbm_min_child_samples=5,
        )
        pred_a = BaselineRegressor(cfg).fit(self.x, self.y).predict(self.x[:6])
        pred_b = BaselineRegressor(cfg).fit(self.x, self.y).predict(self.x[:6])
        self.assertEqual(pred_a.shape, (6, 3))
        self.assertTrue(np.all(np.isfinite(pred_a)))
        np.testing.assert_array_equal(pred_a, pred_b)

    def test_lightgbm_normalizes_sample_weight_scale(self) -> None:
        cfg = BaselineRegressorConfig(
            model_type="lightgbm",
            n_estimators=20,
            n_jobs=1,
            lgbm_num_leaves=7,
            lgbm_min_child_samples=5,
        )
        weights = np.linspace(0.1, 2.0, self.x.shape[0])
        pred_a = BaselineRegressor(cfg).fit(self.x, self.y, weights).predict(self.x)
        pred_b = BaselineRegressor(cfg).fit(
            self.x, self.y, weights * 1e-20
        ).predict(self.x)
        np.testing.assert_allclose(pred_a, pred_b, rtol=1e-12, atol=1e-12)

    def test_unknown_model_type_is_rejected(self) -> None:
        cfg = BaselineRegressorConfig(model_type="unknown")
        with self.assertRaisesRegex(ValueError, "unsupported model_type"):
            BaselineRegressor(cfg)


if __name__ == "__main__":
    unittest.main()
