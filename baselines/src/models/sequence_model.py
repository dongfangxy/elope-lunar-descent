from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class SequenceModelConfig:
    context: int = 2
    alpha: float = 1.0


class SequenceModel:
    def __init__(self, cfg: SequenceModelConfig | None = None) -> None:
        self.cfg = cfg or SequenceModelConfig()
        self.model = Ridge(alpha=self.cfg.alpha, random_state=42)
        self.feature_dim: int | None = None

    def _build_context(self, x_seq: np.ndarray) -> np.ndarray:
        c = self.cfg.context
        n, d = x_seq.shape
        self.feature_dim = d
        padded = np.pad(x_seq, ((c, c), (0, 0)), mode="edge")
        rows = []
        for i in range(n):
            chunk = padded[i : i + 2 * c + 1].reshape(-1)
            rows.append(chunk)
        return np.vstack(rows)

    def fit(self, x_seq: np.ndarray, y_seq: np.ndarray) -> "SequenceModel":
        x_ctx = self._build_context(x_seq)
        self.model.fit(x_ctx, y_seq)
        return self

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        x_ctx = self._build_context(x_seq)
        return np.asarray(self.model.predict(x_ctx), dtype=np.float64)
