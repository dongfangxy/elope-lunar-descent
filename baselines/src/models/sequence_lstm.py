from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SequenceVelocityTCN(nn.Module):
    """Temporal convolutional network over the timestamp axis.

    Much more stable to train than an LSTM on short sequences (the LSTM's
    recurrence suffers vanishing gradients over 120 timesteps on this small
    dataset), while still exploiting temporal structure via dilated convolutions.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        kernel: int = 5,
        layers: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Conv1d(
            input_dim, hidden_dim, kernel, padding=kernel // 2
        )
        self.blocks = nn.ModuleList()
        for i in range(layers):
            dilation = 2 ** i
            padding = (kernel - 1) * dilation // 2
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(
                        hidden_dim,
                        hidden_dim,
                        kernel,
                        dilation=dilation,
                        padding=padding,
                    ),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
        self.head = nn.Conv1d(hidden_dim, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x.transpose(1, 2))  # (B, D, T)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h).transpose(1, 2)  # (B, T, 3)


class BoundedResidualTCN(SequenceVelocityTCN):
    """TCN that predicts a bounded correction around an external prior.

    The output head is initialized to zero, so the initial model is exactly the
    unchanged prior rather than a random velocity predictor.  ``tanh`` bounds
    every axis correction and prevents a small ELOPE training split from
    producing destructive outer-fold updates.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        kernel: int = 5,
        layers: int = 4,
        dropout: float = 0.2,
        residual_cap: float = 20.0,
    ) -> None:
        if not np.isfinite(residual_cap) or residual_cap <= 0.0:
            raise ValueError("residual_cap must be finite and positive")
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            kernel=kernel,
            layers=layers,
            dropout=dropout,
        )
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer(
            "residual_cap",
            torch.tensor(float(residual_cap), dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw_residual = super().forward(x)
        return torch.tanh(raw_residual) * self.residual_cap


class SequenceVelocityLSTM(nn.Module):
    """Bidirectional LSTM mapping per-timestamp features to 3-D velocity."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        direction_factor = 2 if bidirectional else 1
        self.head = nn.Linear(hidden_dim * direction_factor, 3)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.dropout(out))


def normalized_velocity_loss(
    pred: torch.Tensor,
    true: torch.Tensor,
    altitude: torch.Tensor,
    loss_type: str = "norm",
) -> torch.Tensor:
    """Metric-aligned loss over a batch of sequences.

    ``loss_type='norm'`` minimizes per-timestamp ||err||/z (matches the official
    score). ``loss_type='wmse'`` minimizes altitude-weighted squared error
    sum_t (||err||/z)^2, which is smoother to optimize.
    """
    err = torch.linalg.vector_norm(pred - true, dim=-1)  # (B, T)
    if loss_type == "norm":
        per_sequence = err / altitude  # (B, T)
        return per_sequence.mean(dim=-1).mean()
    if loss_type == "wmse":
        per_sequence = (err / altitude) ** 2
        return per_sequence.mean(dim=-1).mean()
    raise ValueError(f"unknown loss_type {loss_type}")


def train_one_epoch(
    model: nn.Module,
    sequences: list[np.ndarray],
    labels: list[np.ndarray],
    altitudes: list[np.ndarray],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int = 8,
    loss_type: str = "norm",
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    perm = torch.randperm(len(sequences))
    for start in range(0, len(perm), batch_size):
        idx = perm[start : start + batch_size]
        x = torch.as_tensor(
            np.stack([sequences[i] for i in idx]), dtype=torch.float32, device=device
        )
        y = torch.as_tensor(
            np.stack([labels[i] for i in idx]), dtype=torch.float32, device=device
        )
        z = torch.as_tensor(
            np.stack([altitudes[i] for i in idx]), dtype=torch.float32, device=device
        )
        optimizer.zero_grad()
        pred = model(x)
        loss = normalized_velocity_loss(pred, y, z, loss_type=loss_type)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def predict_sequences(
    model: nn.Module,
    sequences: list[np.ndarray],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        x = torch.as_tensor(np.stack(batch), dtype=torch.float32, device=device)
        preds.append(model(x).cpu().numpy())
    return np.concatenate(preds, axis=0)
