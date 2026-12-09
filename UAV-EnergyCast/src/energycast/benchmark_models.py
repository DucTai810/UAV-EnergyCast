"""CPU baseline architectures with one declared, past-window forecasting wrapper.

DLinear and PatchTST retain their temporal decomposition/patching designs but
use an explicit multivariate power readout. These are named MV adaptations,
not replicas of the authors' complete long-horizon training configurations.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .adaptive_models import window_transform_numpy


NEURAL_FAMILIES = ("DLinear_MV", "LSTM", "GRU", "StandardTCN", "PatchTST_MV")


class LeftConv(nn.Module):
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


class DLinearMV(nn.Module):
    def __init__(self, lookback, horizon):
        super().__init__()
        self.seasonal = nn.Linear(lookback, horizon)
        self.trend = nn.Linear(lookback, horizon)
        self.mix = nn.Linear(3, 1, bias=False)
        for head in (self.seasonal, self.trend):
            nn.init.normal_(head.weight, std=.01)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            self.mix.weight.copy_(torch.tensor([[1., .01, .01]]))

    def forward(self, x):
        channels = x.transpose(1, 2)
        # Centered smoothing stays entirely inside the already observed window.
        trend = F.avg_pool1d(F.pad(channels, (12, 12), mode="replicate"), 25, stride=1)
        projected = self.seasonal(channels - trend) + self.trend(trend)
        return self.mix(projected.transpose(1, 2)).squeeze(-1)


class PatchTSTMV(nn.Module):
    def __init__(self, lookback, horizon, width, dropout):
        super().__init__()
        self.patch_length, self.stride = 8, 4
        self.n_patches = (lookback + self.stride - self.patch_length) // self.stride + 1
        self.embed = nn.Linear(self.patch_length, width)
        self.position = nn.Parameter(torch.zeros(self.n_patches, width))
        layer = nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=width * 4, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(self.n_patches * width, horizon)
        self.mix = nn.Linear(3, 1, bias=False)
        nn.init.normal_(self.head.weight, std=.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.mix.weight.copy_(torch.tensor([[1., .01, .01]]))

    def forward(self, x):
        batch = len(x)
        channels = F.pad(x.transpose(1, 2), (0, self.stride), mode="replicate")
        patches = channels.unfold(-1, self.patch_length, self.stride)
        tokens = self.embed(patches).reshape(batch * 3, self.n_patches, -1) + self.position
        encoded = self.encoder(tokens).reshape(batch, 3, -1)
        return self.mix(self.head(encoded).transpose(1, 2)).squeeze(-1)


class BenchmarkMean(nn.Module):
    def __init__(self, family, floor, lookback=30, horizon=60, width=24, dropout=.1, temperature=.02):
        super().__init__()
        if family not in NEURAL_FAMILIES or lookback < 8 or width % 4 or temperature <= 0:
            raise ValueError("Invalid baseline architecture settings")
        self.family, self.lookback, self.horizon = family, lookback, horizon
        self.temperature = temperature
        self.register_buffer("floor", torch.as_tensor(floor, dtype=torch.float32))
        if self.floor.shape != (3,) or (self.floor <= 0).any():
            raise ValueError("Positive three-channel normalization floor required")
        if family == "DLinear_MV":
            self.core = DLinearMV(lookback, horizon)
        elif family == "PatchTST_MV":
            self.core = PatchTSTMV(lookback, horizon, width, dropout)
        elif family in ("LSTM", "GRU"):
            recurrent = nn.LSTM if family == "LSTM" else nn.GRU
            self.core = recurrent(3, width, num_layers=2, batch_first=True, dropout=dropout)
            self.head = nn.Linear(width, horizon)
        else:
            self.core = nn.Sequential(nn.Conv1d(3, width, 1),
                *[StandardBlock(width, dilation, dropout) for dilation in (1, 2, 4, 8)])
            self.head = nn.Linear(width, horizon)
        if hasattr(self, "head"):
            nn.init.normal_(self.head.weight, std=.01)
            nn.init.zeros_(self.head.bias)

    def forward(self, raw):
        if raw.ndim != 3 or raw.shape[1:] != (self.lookback, 3):
            raise ValueError("Expected batch / declared history / three observed channels")
        mean = raw.mean(dim=1, keepdim=True)
        scale = torch.maximum(raw.var(dim=1, unbiased=False, keepdim=True).sqrt(), self.floor[None, None])
        x = (raw - mean) / scale
        if self.family in ("DLinear_MV", "PatchTST_MV"):
            delta = self.core(x)
        elif self.family in ("LSTM", "GRU"):
            delta = self.head(self.core(x)[0][:, -1])
        else:
            delta = self.head(self.core(x.transpose(1, 2))[:, :, -1])
        s = scale[:, 0, 0, None]
        base = mean[:, 0, 0, None]
        power = self.temperature * s * F.softplus((base / s + delta) / self.temperature)
        return power, power.cumsum(dim=-1) / 3600.


def tabular_windows(raw, floor):
    normalized, base, scale = window_transform_numpy(raw, floor)
    return normalized.reshape(len(raw), -1), base, scale


def tabular_prediction(estimator, raw, floor):
    features, base, scale = tabular_windows(raw, floor)
    delta = estimator.predict(features)
    return np.maximum(0, base[:, None] + scale[:, None] * delta).astype(np.float32)


def make_benchmark(family, config, floor):
    return BenchmarkMean(family, floor, lookback=config["lookback_s"], horizon=max(config["horizons_s"]),
                         width=config["channels"], dropout=config["dropout"],
                         temperature=config["positive_output_temperature_fraction"])
