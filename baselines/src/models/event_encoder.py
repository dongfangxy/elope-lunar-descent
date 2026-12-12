"""Event encoder and pretraining heads for stage 3.

The encoder maps a window of ``n_frames`` event-intensity frames to a fixed
``hidden``-dim feature.  It is pretrained with a next-frame prediction task
(self-supervised, no labels), frozen, then reused for a small velocity head.

``next_frame_loss`` is a masked weighted L2 that normalizes positive and
background pixels separately so sparse windows do not get a trivially small
loss, and so the model cannot win by predicting all zeros.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu_pool(
    in_ch: int, out_ch: int, kernel: int = 3, stride: int = 2
) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(stride),
    )


class EventEncoderCNN(nn.Module):
    """Small 2D CNN treating the ``n_frames`` history as input channels."""

    def __init__(
        self, in_channels: int = 5, base: int = 32, hidden: int | None = None, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.out_dim = base * 8
        self.features = nn.Sequential(
            conv_bn_relu_pool(in_channels, base, 3, 2),
            conv_bn_relu_pool(base, base * 2, 3, 2),
            conv_bn_relu_pool(base * 2, base * 4, 3, 2),
            conv_bn_relu_pool(base * 4, base * 8, 3, 2),
        )
        self.mixer = nn.Conv2d(base * 8, base * 8, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(self.out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_frames, H, W)
        h = self.features(x)
        h = self.mixer(h)
        z = self.pool(h).flatten(1)
        z = self.norm(z)
        return self.dropout(z)


class NextFrameDecoder(nn.Module):
    """Conv-transpose decoder from the encoder feature to a single frame.

    With ``use_aux`` the body-rate vector is projected and added to the feature,
    forcing the encoder to supply the (de-rotated) translational motion.
    """

    def __init__(
        self,
        hidden: int = 256,
        out_h: int = 128,
        base: int = 128,
        aux_dim: int = 3,
        use_aux: bool = False,
    ) -> None:
        super().__init__()
        self.linear = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.use_aux = use_aux
        self.cond = None
        if use_aux:
            self.cond = nn.Sequential(
                nn.Linear(aux_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, hidden),
            )
        channels = [base, base // 2, base // 4, base // 8, base // 16, base // 32, base // 64]
        layers = []
        in_ch = hidden
        for out_ch in channels:
            layers.append(
                nn.ConvTranspose2d(in_ch, max(out_ch, 1), 4, stride=2, padding=1)
            )
            layers.append(nn.ReLU(inplace=True))
            in_ch = max(out_ch, 1)
        layers.append(nn.ConvTranspose2d(in_ch, 1, 4, stride=2, padding=1))
        self.deconv = nn.Sequential(*layers)
        self.out_h = out_h

    def forward(self, z: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        # z: (B, hidden) -> (B, hidden, 1, 1) -> upsample to (B, 1, 2^k, 2^k)
        h = self.linear(z)
        if self.cond is not None and aux is not None:
            h = h + self.cond(aux)
        h = h.unsqueeze(-1).unsqueeze(-1)
        out = self.deconv(h)
        if out.shape[-1] != self.out_h:
            out = F.interpolate(out, size=(self.out_h, self.out_h), mode="bilinear", align_corners=False)
        return out


def next_frame_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Masked weighted L2 for next-frame prediction.

    Positive (non-empty) pixels are normalized by their count; background
    pixels carry weight 0.1 so the model cannot win by predicting zeros.
    """
    tgt = target.clamp(0.0, 2.0)
    mask = (tgt > 0.05).float()
    diff_sq = (pred - tgt) ** 2
    pos_den = mask.sum(dim=(1, 2, 3)).clamp(min=8.0)
    neg_den = (1.0 - mask).sum(dim=(1, 2, 3)).clamp(min=8.0)
    pos = (diff_sq * mask).sum(dim=(1, 2, 3)) / pos_den
    neg = (diff_sq * (1.0 - mask)).sum(dim=(1, 2, 3)) / neg_den
    return (pos + 0.1 * neg).mean()


class VelocityHead(nn.Module):
    """Small MLP from encoder feature + aux to three-axis velocity."""

    def __init__(self, feature_dim: int, aux_dim: int, hidden: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim + aux_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, z: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, aux], dim=1))
