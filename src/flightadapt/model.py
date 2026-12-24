"""Compact recurrent multi-step forecaster."""

import torch
from torch import nn


class GRUForecaster(nn.Module):
    def __init__(self, channels: int = 8, hidden: int = 96, horizon: int = 8):
        super().__init__()
        self.encoder = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, horizon * channels))
        self.channels = channels
        self.horizon = horizon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.encoder(x)
        return self.head(h[-1]).view(x.shape[0], self.horizon, self.channels)
