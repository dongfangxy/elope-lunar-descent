from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.train_residual_tcn_cv import (
    _sequence_arrays,
    split_train_early_groups,
)
from src.models.sequence_lstm import BoundedResidualTCN


class ResidualTcnTest(unittest.TestCase):
    def test_zero_initialized_head_preserves_prior(self) -> None:
        torch.manual_seed(42)
        model = BoundedResidualTCN(
            input_dim=5,
            hidden_dim=8,
            kernel=3,
            layers=2,
            dropout=0.0,
            residual_cap=7.5,
        )
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(2, 12, 5))
        self.assertEqual(tuple(output.shape), (2, 12, 3))
        torch.testing.assert_close(output, torch.zeros_like(output), rtol=0.0, atol=0.0)

    def test_residual_output_is_bounded(self) -> None:
        model = BoundedResidualTCN(
            input_dim=3,
            hidden_dim=4,
            kernel=3,
            layers=1,
            dropout=0.0,
            residual_cap=2.0,
        )
        with torch.no_grad():
            model.head.bias.fill_(100.0)
            output = model(torch.zeros(1, 5, 3))
        self.assertTrue(torch.all(output <= 2.0))
        self.assertTrue(torch.all(output >= -2.0))

    def test_early_stop_split_is_deterministic_and_disjoint(self) -> None:
        groups = np.arange(10)
        train_a, early_a = split_train_early_groups(groups, 0.2, 43)
        train_b, early_b = split_train_early_groups(groups, 0.2, 43)
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(early_a, early_b)
        self.assertEqual(set(train_a) & set(early_a), set())
        self.assertEqual(set(train_a) | set(early_a), set(groups))
        self.assertGreaterEqual(len(train_a), 2)
        self.assertGreaterEqual(len(early_a), 1)

    def test_unequal_sequence_lengths_are_rejected(self) -> None:
        values = np.zeros((5, 2), dtype=np.float64)
        groups = np.array([0, 0, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, "equal sequence lengths"):
            _sequence_arrays(values, groups)


if __name__ == "__main__":
    unittest.main()
