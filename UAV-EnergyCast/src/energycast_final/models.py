"""Final-phase forecasters for the residual study (EXP70) and its follow-ups (EXP71, EXP72).

Preflight finding (docs/final_phase/00_preflight_audit.md): the historical V5/V6 forecasters already predict a
correction around an anchor. V5Forecaster.forward returns  T*s*softplus((m/s + f)/T)  where m and s are the
mean and the floored standard deviation of the target channel over the 30-s input window, and the encoder reads
the window normalised by its own mean and std. That is residual learning around a 30-s moving average with a
local scale. This module therefore changes only one factor at a time:

  AnchoredForecaster(scale_mode="local")   anchor b = source-selected moving average of the target (window k_j),
                                           scale s = floored std of the target over the 30-s window   (candidate RES-local)
  AnchoredForecaster(scale_mode="fixed")   same anchor, scale = one source-train constant per target   (RES-fixed)
  AnchoredForecaster(scale_mode="global")  no anchor: inputs normalised with source-train channel statistics,
                                           output around the source-train target mean and std         (direct comparator)

With scale_mode="local" and k_j = 30 the module computes exactly what V5Forecaster("StandardTCN") computes; the
module names and creation order are the same, so the same seed gives the same initial weights
(tests/final/test_final_models.py checks both). The output mapping is the historical temperature-softplus for every
variant, so zero speed stays reachable and the output constraint is identical across matched controls.

Anchors and scales are passed in as `aux` (B, 2 * n_targets): [b_1, s_1, b_2, s_2, ...], computed by
`anchor_features` from the observed prefix only. The model ignores aux in "global" mode and uses only the b
columns in "fixed" mode.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from energycast_v5.models import StandardBlock
from energycast_v6 import models as v6_models

MODES = ("local", "fixed", "global")


class AnchoredForecaster(nn.Module):
    uses_regime = True   # the V6 training loop passes its optional per-window array (here: aux) to forward

    def __init__(self, channels: tuple, targets: tuple, floor, scale_mode="local", fixed_scale=None, global_stats=None,
                 width=24, lookback=30, horizon=60, dropout=.1, temperature=.02, dilations=(1, 2, 4, 8)):
        super().__init__()
        if scale_mode not in MODES or not targets or any(t not in channels for t in targets) or temperature <= 0:
            raise ValueError("Invalid anchored forecaster settings")
        self.channels, self.targets = tuple(channels), tuple(targets)
        self.lookback, self.horizon, self.temperature, self.scale_mode = lookback, horizon, temperature, scale_mode
        self.target_index = [self.channels.index(t) for t in self.targets]
        floor = torch.as_tensor(np.asarray(floor, dtype=np.float32))
        if floor.shape != (len(channels),) or (floor <= 0).any():
            raise ValueError("One positive floor per channel required")
        self.register_buffer("floor", floor)
        if scale_mode == "fixed":
            fs = torch.as_tensor([float(fixed_scale[t]) for t in self.targets], dtype=torch.float32)
            if (fs <= 0).any():
                raise ValueError("Fixed scales must be positive")
            self.register_buffer("fixed_scale", fs)
        if scale_mode == "global":
            g = global_stats
            self.register_buffer("in_mean", torch.as_tensor(g["channel_mean"], dtype=torch.float32))
            self.register_buffer("in_std", torch.as_tensor(np.maximum(g["channel_std"], 1e-6), dtype=torch.float32))
            self.register_buffer("out_mean", torch.as_tensor([g["target_mean"][t] for t in self.targets], dtype=torch.float32))
            self.register_buffer("out_std", torch.as_tensor([g["target_std"][t] for t in self.targets], dtype=torch.float32))
        c = len(channels)
        self.encoder = nn.Sequential(nn.Conv1d(c, width, 1), *[StandardBlock(width, d, dropout) for d in dilations])
        self.heads = nn.ModuleDict()
        for name in self.targets:
            head = nn.Linear(width, horizon)
            nn.init.normal_(head.weight, std=.01)
            nn.init.zeros_(head.bias)
            self.heads[name] = head

    def forward(self, raw, aux=None):
        if raw.ndim != 3 or raw.shape[1:] != (self.lookback, len(self.channels)):
            raise ValueError("Expected (batch, lookback, channels)")
        if self.scale_mode == "global":
            xn = (raw - self.in_mean[None, None]) / self.in_std[None, None]
        else:
            if aux is None or aux.shape != (len(raw), 2 * len(self.targets)):
                raise ValueError("aux (B, 2 * n_targets) with anchor and scale per target required")
            mean = raw.mean(dim=1, keepdim=True)
            scale = torch.maximum(raw.var(dim=1, unbiased=False, keepdim=True).sqrt(), self.floor[None, None])
            xn = (raw - mean) / scale
        z = self.encoder(xn.transpose(1, 2))[:, :, -1]
        out = {}
        for j, name in enumerate(self.targets):
            delta = self.heads[name](z)
            if self.scale_mode == "global":
                b, s = self.out_mean[j], self.out_std[j]
            else:
                b = aux[:, 2 * j, None]
                s = aux[:, 2 * j + 1, None] if self.scale_mode == "local" else self.fixed_scale[j]
            out[name] = self.temperature * s * F.softplus((b / s + delta) / self.temperature)
        return out


def anchor_features(x: np.ndarray, channels, targets, ma_windows: dict, floor, scale_window=30) -> np.ndarray:
    """aux columns [b_j, s_j] from the observed prefix x (n, L, C) ending at the origin.

    b_j: mean of the last ma_windows[target] seconds of the target channel (the source-selected moving average);
    s_j: floored population std of the target channel over the last `scale_window` seconds (the scale the
    historical models use). Both use inputs at or before the origin only.
    """
    x = np.asarray(x, dtype=np.float64)
    floor = np.asarray(floor, dtype=np.float64)
    cols = []
    for t in targets:
        i = list(channels).index(t)
        k = int(ma_windows[t])
        if not 1 <= k <= x.shape[1] or scale_window > x.shape[1]:
            raise ValueError("Anchor or scale window longer than the supplied prefix")
        cols.append(x[:, -k:, i].mean(axis=1))
        cols.append(np.maximum(x[:, -scale_window:, i].std(axis=1), floor[i]))
    return np.stack(cols, axis=1).astype(np.float32)


def build(options: dict, floor) -> nn.Module:
    """Rebuild a final-phase forecaster from its stored options; other kinds go to the V6 builder unchanged."""
    if options["kind"] != "Anchored":
        return v6_models.build(options, floor)
    return AnchoredForecaster(tuple(options["channels"]), tuple(options["targets"]), floor,
                              scale_mode=options["scale_mode"], fixed_scale=options.get("fixed_scale"),
                              global_stats=options.get("global_stats"), width=options["width"],
                              lookback=options.get("lookback", 30), dilations=tuple(options.get("dilations", (1, 2, 4, 8))))


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
