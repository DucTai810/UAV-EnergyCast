"""V6 forecasters: ACEM-Net (provisional working name, not a novelty claim) and its matched controls.

All variants reuse the verified V5 causal TCN pieces (energycast_v5.models.StandardBlock, LeftConv) and the
V5 output transform (temperature-softplus around the window mean of the target channel, so zero speed is
reachable). Every encoder sees the same five matched input channels as the V5 controls.

Variants (one class, selected by arguments):
  fusion="gated", regime_dim>0   ACEM-Net: two task encoders, gated cross-task exchange, gates see r_t
  fusion="gated", regime_dim=0   ACEM-Net without flight-regime conditioning
  fusion="fixed"                 dual encoder with fixed (ungated, g = 1) exchange
  fusion="none"                  dual encoder without exchange (equivalent to two independent encoders)
  shared_blocks=k, fusion="none" partial hard sharing: input conv and the first k blocks shared, rest per task

Fusion acts on the last-time-step representation (the same point V5 reads its heads from):
  g_P = sigmoid(G_P([z_P, z_v, r]))   z'_P = z_P + g_P * F_vP(z_v)
  g_v = sigmoid(G_v([z_v, z_P, r]))   z'_v = z_v + g_v * F_Pv(z_P)
r_t is computed from the observed window only (energycast_v6.regimes). Gate values are diagnostics of the
fitted function, not causal explanations.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from energycast_v5.models import FAMILIES, StandardBlock, V5Forecaster  # noqa: F401

P, V = "power_w", "hspeed_mps"
FUSIONS = ("gated", "fixed", "none")


class DualEncoderForecaster(nn.Module):
    uses_regime = True   # forward accepts (raw, regime); regime is ignored when regime_dim == 0

    def __init__(self, channels: tuple, floor, width=24, fusion="gated", regime_dim=0, shared_blocks=0,
                 lookback=30, horizon=60, dropout=.1, temperature=.02, dilations=(1, 2, 4, 8)):
        super().__init__()
        if fusion not in FUSIONS or P not in channels or V not in channels or temperature <= 0:
            raise ValueError("Invalid ACEM settings")
        if not 0 <= shared_blocks <= len(dilations) or (shared_blocks and fusion != "none"):
            raise ValueError("Partial sharing is evaluated without cross-task fusion")
        if regime_dim and fusion != "gated":
            raise ValueError("Regime features enter only through the gates")
        self.channels, self.targets = tuple(channels), (P, V)
        self.lookback, self.horizon, self.temperature = lookback, horizon, temperature
        self.fusion, self.regime_dim, self.shared_blocks = fusion, int(regime_dim), int(shared_blocks)
        self.target_index = [self.channels.index(t) for t in self.targets]
        floor = torch.as_tensor(np.asarray(floor, dtype=np.float32))
        if floor.shape != (len(channels),) or (floor <= 0).any():
            raise ValueError("One positive floor per channel required")
        self.register_buffer("floor", floor)
        c = len(channels)
        k = self.shared_blocks
        if k:
            self.stem = nn.Sequential(nn.Conv1d(c, width, 1), *[StandardBlock(width, d, dropout) for d in dilations[:k]])
            self.enc_P = nn.Sequential(*[StandardBlock(width, d, dropout) for d in dilations[k:]])
            self.enc_v = nn.Sequential(*[StandardBlock(width, d, dropout) for d in dilations[k:]])
        else:
            self.stem = None
            self.enc_P = nn.Sequential(nn.Conv1d(c, width, 1), *[StandardBlock(width, d, dropout) for d in dilations])
            self.enc_v = nn.Sequential(nn.Conv1d(c, width, 1), *[StandardBlock(width, d, dropout) for d in dilations])
        if fusion in ("gated", "fixed"):
            self.F_vP, self.F_Pv = nn.Linear(width, width), nn.Linear(width, width)
        if fusion == "gated":
            self.G_P = nn.Linear(2 * width + self.regime_dim, width)
            self.G_v = nn.Linear(2 * width + self.regime_dim, width)
        self.heads = nn.ModuleDict()
        for name in self.targets:
            head = nn.Linear(width, horizon)
            nn.init.normal_(head.weight, std=.01)
            nn.init.zeros_(head.bias)
            self.heads[name] = head
        self.last_gates = None

    def encode(self, xn, regime=None):
        """xn: normalised window (B, L, C). Returns fused (z_P, z_v) at the last time step."""
        h = xn.transpose(1, 2)
        if self.stem is not None:
            h = self.stem(h)
            z_p, z_v = self.enc_P(h)[:, :, -1], self.enc_v(h)[:, :, -1]
        else:
            z_p, z_v = self.enc_P(h)[:, :, -1], self.enc_v(h)[:, :, -1]
        if self.fusion == "fixed":
            return z_p + self.F_vP(z_v), z_v + self.F_Pv(z_p)
        if self.fusion == "gated":
            extra = []
            if self.regime_dim:
                if regime is None or regime.shape != (len(xn), self.regime_dim):
                    raise ValueError("Regime features (B, regime_dim) required")
                extra = [regime]
            g_p = torch.sigmoid(self.G_P(torch.cat([z_p, z_v] + extra, dim=1)))
            g_v = torch.sigmoid(self.G_v(torch.cat([z_v, z_p] + extra, dim=1)))
            self.last_gates = (g_p.detach(), g_v.detach())
            return z_p + g_p * self.F_vP(z_v), z_v + g_v * self.F_Pv(z_p)
        return z_p, z_v

    def forward(self, raw, regime=None):
        if raw.ndim != 3 or raw.shape[1:] != (self.lookback, len(self.channels)):
            raise ValueError("Expected (batch, lookback, channels)")
        mean = raw.mean(dim=1, keepdim=True)
        scale = torch.maximum(raw.var(dim=1, unbiased=False, keepdim=True).sqrt(), self.floor[None, None])
        z = dict(zip(self.targets, self.encode((raw - mean) / scale, regime)))
        out = {}
        for name, idx in zip(self.targets, self.target_index):
            delta = self.heads[name](z[name])
            s, base = scale[:, 0, idx, None], mean[:, 0, idx, None]
            out[name] = self.temperature * s * F.softplus((base / s + delta) / self.temperature)
        return out


class RegimeConditionedForecaster(nn.Module):
    """Single-task V5 StandardTCN whose head also reads r_t (EXP62 candidate R1). With regime_dim=0 it is the
    V5 architecture; the V5 class itself is used for that case so that V5 fits are reproduced exactly."""
    uses_regime = True

    def __init__(self, channels: tuple, target: str, floor, width=24, regime_dim=10, lookback=30, horizon=60,
                 dropout=.1, temperature=.02, dilations=(1, 2, 4, 8)):
        super().__init__()
        if target not in channels or regime_dim <= 0 or temperature <= 0:
            raise ValueError("Invalid regime-conditioned settings")
        self.channels, self.targets = tuple(channels), (target,)
        self.lookback, self.horizon, self.temperature, self.regime_dim = lookback, horizon, temperature, regime_dim
        self.target_index = [self.channels.index(target)]
        floor = torch.as_tensor(np.asarray(floor, dtype=np.float32))
        if floor.shape != (len(channels),) or (floor <= 0).any():
            raise ValueError("One positive floor per channel required")
        self.register_buffer("floor", floor)
        self.encoder = nn.Sequential(nn.Conv1d(len(channels), width, 1), *[StandardBlock(width, d, dropout) for d in dilations])
        head = nn.Linear(width + regime_dim, horizon)
        nn.init.normal_(head.weight, std=.01)
        nn.init.zeros_(head.bias)
        self.heads = nn.ModuleDict({target: head})

    def forward(self, raw, regime=None):
        if raw.ndim != 3 or raw.shape[1:] != (self.lookback, len(self.channels)):
            raise ValueError("Expected (batch, lookback, channels)")
        if regime is None or regime.shape != (len(raw), self.regime_dim):
            raise ValueError("Regime features (B, regime_dim) required")
        mean = raw.mean(dim=1, keepdim=True)
        scale = torch.maximum(raw.var(dim=1, unbiased=False, keepdim=True).sqrt(), self.floor[None, None])
        z = self.encoder(((raw - mean) / scale).transpose(1, 2))[:, :, -1]
        name, idx = self.targets[0], self.target_index[0]
        delta = self.heads[name](torch.cat([z, regime], dim=1))
        s, base = scale[:, 0, idx, None], mean[:, 0, idx, None]
        return {name: self.temperature * s * F.softplus((base / s + delta) / self.temperature)}


def build(options: dict, floor) -> nn.Module:
    """Rebuild any V6 forecaster (or the V5 single-task/shared TCN) from its stored options."""
    kind = options["kind"]
    ch = tuple(options["channels"])
    if kind == "V5Forecaster":
        return V5Forecaster("StandardTCN", ch, tuple(options["targets"]), floor, width=options["width"])
    if kind == "DualEncoder":
        return DualEncoderForecaster(ch, floor, width=options["width"], fusion=options["fusion"],
                                     regime_dim=options["regime_dim"], shared_blocks=options["shared_blocks"])
    if kind == "RegimeConditioned":
        return RegimeConditionedForecaster(ch, options["targets"][0], floor, width=options["width"],
                                           regime_dim=options["regime_dim"])
    raise ValueError(kind)


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def non_head_parameters(model: nn.Module):
    """Parameters below the heads (the V5 'shared' set for single-encoder models; encoders + fusion for ACEM)."""
    return [p for n, p in model.named_parameters() if not n.startswith("heads.")]
