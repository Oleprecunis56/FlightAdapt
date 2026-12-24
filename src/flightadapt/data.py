"""Flight-level loading, normalization and windowing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .simulate import CHANNELS

REQUIRED = ["time_s", *CHANNELS]


def load_flights(folder: str | Path) -> list[np.ndarray]:
    paths = sorted(Path(folder).glob("*.csv"))
    if not paths:
        raise ValueError(f"No CSV flight files found in {folder}")
    flights = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = set(REQUIRED) - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        values = frame[REQUIRED].to_numpy(dtype=np.float32)
        if len(values) < 20 or not np.isfinite(values).all():
            raise ValueError(f"{path}: need at least 20 finite rows")
        if not np.all(np.diff(values[:, 0]) > 0):
            raise ValueError(f"{path}: time_s must be strictly increasing")
        flights.append(values[:, 1:])
    return flights


class WindowDataset(Dataset):
    def __init__(self, flights: list[np.ndarray], mean: np.ndarray, std: np.ndarray,
                 context: int = 32, horizon: int = 8):
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        scale = np.maximum(std, 1e-5)
        for flight in flights:
            z = (flight - mean) / scale
            for start in range(len(z) - context - horizon + 1):
                self.samples.append((z[start:start + context], z[start + context:start + context + horizon]))
        if not self.samples:
            raise ValueError("Not enough rows to create a context/horizon window")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.from_numpy(y)


def stats(flights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    values = np.concatenate(flights, axis=0)
    return values.mean(axis=0).astype(np.float32), values.std(axis=0).astype(np.float32)
