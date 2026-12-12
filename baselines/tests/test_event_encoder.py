from __future__ import annotations

import unittest

import torch

from src.models.event_encoder import (
    EventEncoderCNN,
    NextFrameDecoder,
    VelocityHead,
    next_frame_loss,
)


class EventEncoderTest(unittest.TestCase):
    def test_encoder_output_shape(self) -> None:
        encoder = EventEncoderCNN(in_channels=5, hidden=256)
        x = torch.zeros(4, 5, 128, 128)
        z = encoder(x)
        self.assertEqual(tuple(z.shape), (4, 256))
        self.assertEqual(encoder.out_dim, 256)

    def test_decoder_output_shape(self) -> None:
        decoder = NextFrameDecoder(hidden=256, out_h=128)
        z = torch.zeros(4, 256)
        pred = decoder(z)
        self.assertEqual(tuple(pred.shape), (4, 1, 128, 128))

    def test_encoder_decoder_roundtrip_shape(self) -> None:
        encoder = EventEncoderCNN(in_channels=5)
        decoder = NextFrameDecoder(hidden=encoder.out_dim, out_h=128)
        x = torch.randn(2, 5, 128, 128)
        pred = decoder(encoder(x))
        self.assertEqual(tuple(pred.shape), (2, 1, 128, 128))

    def test_next_frame_loss_zero_target(self) -> None:
        pred = torch.zeros(2, 1, 8, 8)
        target = torch.zeros(2, 1, 8, 8)
        loss = next_frame_loss(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss.item()), 0.0, places=6)

    def test_next_frame_loss_favors_matching_target(self) -> None:
        target = torch.zeros(2, 1, 16, 16)
        target[:, :, 4:12, 4:12] = 1.0
        pred_ok = target.clone()
        pred_bad = torch.zeros_like(target)
        loss_ok = next_frame_loss(pred_ok, target)
        loss_bad = next_frame_loss(pred_bad, target)
        self.assertLess(float(loss_ok.item()), float(loss_bad.item()))

    def test_velocity_head_shape(self) -> None:
        head = VelocityHead(feature_dim=256, aux_dim=9)
        z = torch.randn(3, 256)
        aux = torch.randn(3, 9)
        out = head(z, aux)
        self.assertEqual(tuple(out.shape), (3, 3))


if __name__ == "__main__":
    unittest.main()
