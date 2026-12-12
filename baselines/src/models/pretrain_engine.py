"""Self-supervised pretraining engine for the event encoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.models.event_encoder import EventEncoderCNN, NextFrameDecoder, next_frame_loss


class FramePretrainDataset(Dataset):
    """Per-sequence frame cache dataset with lazy loading.

    ``cache_dir`` holds one ``seq_<gid>.npz`` per sequence.  ``require_valid``
    filters to samples whose next frame has events; ``phase`` filters to
    train (0) / test (1).  The opened NPZ is kept for the whole epoch to avoid
    repeated I/O.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        phase: int | None = None,
        require_valid: bool = True,
        preload: bool = True,
    ) -> None:
        self.files = sorted(Path(cache_dir).glob("seq_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no frame cache files in {cache_dir}")
        self._open: dict[int, np.lib.npyio.NpzFile] = {}
        self._arrays: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._gid: list[int] = []
        self._sample: list[tuple[int, int]] = []  # (file_idx, sample_idx)
        self._phase: list[int] = []
        self.size = 0
        for file_idx, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as data:
                valid = data["valid"]
                phase_arr = data["phase"]
                self.size = int(data["frames"].shape[-1])
                if preload:
                    self._arrays[file_idx] = (
                        np.asarray(data["frames"]),
                        np.asarray(data["next"]),
                        np.asarray(data["rates"]),
                    )
            gid = int(path.stem.split("_")[1])
            for j in range(int(valid.shape[0])):
                if require_valid and not bool(valid[j]):
                    continue
                if phase is not None and int(phase_arr[j]) != phase:
                    continue
                self._sample.append((file_idx, j))
                self._gid.append(gid)
                self._phase.append(int(phase_arr[j]))

    def __len__(self) -> int:
        return len(self._sample)

    def _frames_next_rates(self, file_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arrays = self._arrays.get(file_idx)
        if arrays is not None:
            return arrays
        data = self._open.get(file_idx)
        if data is None:
            data = np.load(self.files[file_idx], allow_pickle=False)
            self._open[file_idx] = data
        return data["frames"], data["next"], data["rates"]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        file_idx, j = self._sample[i]
        frames, nxt, rates = self._frames_next_rates(file_idx)
        return (
            torch.as_tensor(frames[j], dtype=torch.float32),
            torch.as_tensor(nxt[j], dtype=torch.float32),
            torch.as_tensor(rates[j], dtype=torch.float32),
        )

    @property
    def groups(self) -> np.ndarray:
        return np.asarray(self._gid, dtype=np.int64)

    @property
    def phases(self) -> np.ndarray:
        return np.asarray(self._phase, dtype=np.int8)


def _set_deterministic(random_state: int) -> None:
    import random

    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    torch.cuda.manual_seed_all(random_state)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def pretrain_encoder(
    cache_path: str | Path,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    min_lr: float = 1e-4,
    random_state: int = 42,
    in_channels: int = 5,
    hidden: int = 256,
    log_every: int = 50,
) -> tuple[EventEncoderCNN, list[float]]:
    """Pretrain the encoder with next-frame prediction. Returns encoder + losses."""
    _set_deterministic(random_state)
    dataset = FramePretrainDataset(cache_path, require_valid=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    encoder = EventEncoderCNN(in_channels=in_channels, hidden=hidden).to(device)
    decoder = NextFrameDecoder(hidden=hidden, out_h=dataset.size, use_aux=True).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=min_lr
    )
    history: list[float] = []
    step_count = 0
    for epoch in range(epochs):
        encoder.train()
        decoder.train()
        epoch_loss = 0.0
        n_batches = 0
        for frames, nxt, rates in loader:
            frames = frames.to(device)
            nxt = nxt.unsqueeze(1).to(device)  # (B,H,W) -> (B,1,H,W)
            rates = rates.to(device)
            optimizer.zero_grad()
            z = encoder(frames)
            pred = decoder(z, rates)
            loss = next_frame_loss(pred, nxt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(decoder.parameters()), 5.0
            )
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
            step_count += 1
            if step_count % log_every == 0:
                print(f"  step {step_count} loss {float(loss.item()):.5f}", flush=True)
        scheduler.step()
        history.append(epoch_loss / max(n_batches, 1))
        print(f"epoch {epoch + 1}/{epochs} train_loss {history[-1]:.5f}", flush=True)
    return encoder, history


@torch.no_grad()
def extract_features(
    encoder: EventEncoderCNN,
    cache_dir: str | Path,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode every cached window. Returns (features, groups, phase)."""
    dataset = FramePretrainDataset(cache_dir, require_valid=False)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    encoder.eval()
    feats = np.zeros((len(dataset), encoder.out_dim), dtype=np.float32)
    groups = np.zeros(len(dataset), dtype=np.int64)
    phase = np.zeros(len(dataset), dtype=np.int8)
    offset = 0
    for frames, _nxt, _rates in loader:
        frames = frames.to(device)
        z = encoder(frames).cpu().numpy()
        j = min(batch_size, len(dataset) - offset)
        feats[offset : offset + j] = z
        groups[offset : offset + j] = dataset.groups[offset : offset + j]
        phase[offset : offset + j] = dataset.phases[offset : offset + j]
        offset += j
    return feats, groups, phase
