"""V5 forecasters: one causal encoder, one per-second head per target (power and/or speed).

The single-target case is the matched speed (EXP52) or power control. The two-head
StandardTCN case is CEM-Net (EXP53). Architectures follow the EXP24 matched benchmark
(`energycast.benchmark_models`), generalised from 3 channels and a power-only readout
to N channels and named targets. Each output is nonnegative through the same
temperature-softplus around the window mean of the target channel.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

FAMILIES = ("StandardTCN", "GRU", "LSTM", "DLinear")


class LeftConv(nn.Module):
    """Causal dilated convolution: left padding only, so output t sees inputs <= t."""

    def __init__(self, channels, dilation, kernel=3):
        super().__init__()
        self.padding = dilation * (kernel - 1)
        self.conv = weight_norm(nn.Conv1d(channels, channels, kernel, dilation=dilation))

    def forward(self, x):
        return self.conv(F.pad(x, (self.padding, 0)))


class StandardBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.stack = nn.Sequential(LeftConv(channels, dilation), nn.ReLU(), nn.Dropout(dropout),
                                   LeftConv(channels, dilation), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):
        return F.relu(x + self.stack(x))


class V5Forecaster(nn.Module):
    def __init__(self, family: str, channels: tuple, targets: tuple, floor, lookback=30, horizon=60,
                 width=24, dropout=.1, temperature=.02, dilations=(1, 2, 4, 8)):
        super().__init__()
        if family not in FAMILIES or not targets or any(t not in channels for t in targets) or temperature <= 0:
            raise ValueError("Invalid V5 forecaster settings")
        self.family, self.channels, self.targets = family, tuple(channels), tuple(targets)
        self.lookback, self.horizon, self.temperature = lookback, horizon, temperature
        self.target_index = [self.channels.index(t) for t in self.targets]
        floor = torch.as_tensor(np.asarray(floor, dtype=np.float32))
        if floor.shape != (len(channels),) or (floor <= 0).any():
            raise ValueError("One positive floor per channel required")
        self.register_buffer("floor", floor)
        c = len(channels)
        if family == "StandardTCN":
            self.encoder = nn.Sequential(nn.Conv1d(c, width, 1), *[StandardBlock(width, d, dropout) for d in dilations])
        elif family in ("GRU", "LSTM"):
            self.encoder = (nn.LSTM if family == "LSTM" else nn.GRU)(c, width, num_layers=2, batch_first=True, dropout=dropout)
        else:  # DLinear: per-channel seasonal/trend projections, then one channel mix per target
            self.seasonal, self.trend = nn.Linear(lookback, horizon), nn.Linear(lookback, horizon)
            for head in (self.seasonal, self.trend):
                nn.init.normal_(head.weight, std=.01)
                nn.init.zeros_(head.bias)
        self.heads = nn.ModuleDict()
        for name, idx in zip(self.targets, self.target_index):
            if family == "DLinear":
                mix = nn.Linear(c, 1, bias=False)
                with torch.no_grad():
                    mix.weight.fill_(.01)
                    mix.weight[0, idx] = 1.
                self.heads[name] = mix
            else:
                head = nn.Linear(width, horizon)
                nn.init.normal_(head.weight, std=.01)
                nn.init.zeros_(head.bias)
                self.heads[name] = head

    def encode(self, x):
        """Shared representation of the normalised window (used for gradient diagnostics)."""
        if self.family == "StandardTCN":
            return self.encoder(x.transpose(1, 2))[:, :, -1]
        if self.family in ("GRU", "LSTM"):
            return self.encoder(x)[0][:, -1]
        channels = x.transpose(1, 2)
        trend = F.avg_pool1d(F.pad(channels, (12, 12), mode="replicate"), 25, stride=1)   # inside the observed window
        return self.seasonal(channels - trend) + self.trend(trend)                         # (B, C, H)

    def forward(self, raw):
        if raw.ndim != 3 or raw.shape[1:] != (self.lookback, len(self.channels)):
            raise ValueError("Expected (batch, lookback, channels)")
        mean = raw.mean(dim=1, keepdim=True)
        scale = torch.maximum(raw.var(dim=1, unbiased=False, keepdim=True).sqrt(), self.floor[None, None])
        z = self.encode((raw - mean) / scale)
        out = {}
        for name, idx in zip(self.targets, self.target_index):
            delta = self.heads[name](z.transpose(1, 2)).squeeze(-1) if self.family == "DLinear" else self.heads[name](z)
            s, base = scale[:, 0, idx, None], mean[:, 0, idx, None]
            out[name] = self.temperature * s * F.softplus((base / s + delta) / self.temperature)
        return out


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def shared_parameters(model: V5Forecaster):
    return [p for n, p in model.named_parameters() if not n.startswith("heads.")]


# ---------- tabular wrappers (EXP24 window normalisation, one estimator per target) ----------

def window_normalise(x, floor):
    values = np.asarray(x, dtype=np.float64)
    mean = values.mean(axis=1, keepdims=True)
    scale = np.maximum(values.std(axis=1, keepdims=True), np.asarray(floor)[None, None, :])
    return ((values - mean) / scale).astype(np.float32).reshape(len(values), -1), mean[:, 0, :], scale[:, 0, :]


def tabular_targets(x, y, floor, idx):
    features, mean, scale = window_normalise(x, floor)
    return features, (y - mean[:, idx, None]) / scale[:, idx, None]


def tabular_predict(estimator, x, floor, idx):
    features, mean, scale = window_normalise(x, floor)
    return np.maximum(0., mean[:, idx, None] + scale[:, idx, None] * estimator.predict(features)).astype(np.float32)
