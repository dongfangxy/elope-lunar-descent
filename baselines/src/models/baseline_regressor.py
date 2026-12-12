from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor


@dataclass
class BaselineRegressorConfig:
    model_type: str = "random_forest"
    n_estimators: int = 300
    max_depth: int | None = 20
    min_samples_leaf: int = 2
    random_state: int = 42
    n_jobs: int = -1
    hgb_max_iter: int = 300
    hgb_learning_rate: float = 0.05
    hgb_max_leaf_nodes: int = 31
    hgb_min_samples_leaf: int = 10
    hgb_l2_regularization: float = 1.0
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 15
    lgbm_min_child_samples: int = 20
    lgbm_reg_alpha: float = 0.0
    lgbm_reg_lambda: float = 1.0


class BaselineRegressor:
    def __init__(self, cfg: BaselineRegressorConfig | None = None) -> None:
        self.cfg = cfg or BaselineRegressorConfig()
        self._normalize_sample_weight = False
        multioutput_n_jobs = None
        if self.cfg.model_type == "random_forest":
            base = RandomForestRegressor(
                n_estimators=self.cfg.n_estimators,
                max_depth=self.cfg.max_depth,
                min_samples_leaf=self.cfg.min_samples_leaf,
                random_state=self.cfg.random_state,
                n_jobs=self.cfg.n_jobs,
            )
        elif self.cfg.model_type == "hist_gradient_boosting":
            base = HistGradientBoostingRegressor(
                max_iter=self.cfg.hgb_max_iter,
                learning_rate=self.cfg.hgb_learning_rate,
                max_leaf_nodes=self.cfg.hgb_max_leaf_nodes,
                min_samples_leaf=self.cfg.hgb_min_samples_leaf,
                l2_regularization=self.cfg.hgb_l2_regularization,
                random_state=self.cfg.random_state,
            )
            self._normalize_sample_weight = True
        elif self.cfg.model_type == "lightgbm":
            base = LGBMRegressor(
                objective="regression_l2",
                n_estimators=self.cfg.n_estimators,
                learning_rate=self.cfg.lgbm_learning_rate,
                num_leaves=self.cfg.lgbm_num_leaves,
                min_child_samples=self.cfg.lgbm_min_child_samples,
                reg_alpha=self.cfg.lgbm_reg_alpha,
                reg_lambda=self.cfg.lgbm_reg_lambda,
                random_state=self.cfg.random_state,
                n_jobs=self.cfg.n_jobs,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            self._normalize_sample_weight = True
            multioutput_n_jobs = 1
        else:
            raise ValueError(f"unsupported model_type: {self.cfg.model_type}")
        self.model = MultiOutputRegressor(base, n_jobs=multioutput_n_jobs)

    def fit(
        self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> "BaselineRegressor":
        weights = sample_weight
        if weights is not None and self._normalize_sample_weight:
            weights = np.asarray(weights, dtype=np.float64)
            if weights.ndim != 1 or weights.shape[0] != np.asarray(x).shape[0]:
                raise ValueError("sample_weight must have one value per sample")
            if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")
            mean_weight = float(weights.mean())
            if mean_weight <= 0.0:
                raise ValueError("sample_weight must contain at least one positive value")
            weights = weights / mean_weight
        self.model.fit(x, y, sample_weight=weights)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.cfg.model_type == "lightgbm":
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=(
                        "X does not have valid feature names, but "
                        "LGBMRegressor was fitted"
                    ),
                    category=UserWarning,
                )
                prediction = self.model.predict(x)
        else:
            prediction = self.model.predict(x)
        return np.asarray(prediction, dtype=np.float64)
