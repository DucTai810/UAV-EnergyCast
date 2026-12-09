"""Deterministic conditional-mean models A-E; no probabilistic claims."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv(nn.Module):
    def __init__(self, inputs: int, outputs: int, kernel: int, dilation: int):
        super().__init__()
        self.left = (kernel - 1) * dilation
        self.conv = nn.Conv1d(inputs, outputs, kernel, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left, 0)))


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        self.network = nn.Sequential(CausalConv(channels, channels, kernel, dilation), nn.GELU(),
                                     nn.Dropout(dropout), CausalConv(channels, channels, kernel, dilation),
                                     nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.network(x)


class EnergyCast(nn.Module):
    def __init__(self, features=7, horizon=60, variant="D", channels=24,
                 dilations=(1, 2, 4, 8), kernel=3, dropout=.1):
        super().__init__()
        if variant not in "ABCDE" or len(variant) != 1:
            raise ValueError("Expected variant A, B, C, D or E")
        self.variant, self.horizon = variant, horizon
        self.receptive_field = 1 + 2 * (kernel - 1) * sum(dilations)
        self.encoder = nn.Sequential(nn.Conv1d(features, channels, 1),
                                     *[ResidualBlock(channels, kernel, d, dropout) for d in dilations])
        self.power_head = nn.Linear(channels, horizon) if variant != "B" else None
        self.energy_head = nn.Linear(channels, horizon) if variant in "BCD" else None
        # Start near persistence; learned residuals remain unconstrained.
        for head in (self.power_head, self.energy_head):
            if head is not None:
                nn.init.normal_(head.weight, std=.01)
                nn.init.zeros_(head.bias)

    def forward(self, x, last_power_w, power_scale_w):
        z = self.encoder(x.transpose(1, 2))[:, :, -1]
        # Stable inverse softplus gives an exactly nonnegative persistence anchor.
        anchor = (last_power_w[:, None] / power_scale_w).clamp_min(1e-6)
        anchor = anchor + torch.log(-torch.expm1(-anchor))
        p = F.softplus(anchor + self.power_head(z)) * power_scale_w if self.power_head is not None else None
        if self.energy_head is None:
            e = p.cumsum(-1) / 3600
        else:
            # Positive energy increments ensure nondecreasing cumulative means.
            increments = F.softplus(anchor + self.energy_head(z)) * power_scale_w
            e = increments.cumsum(-1) / 3600
        return p, e


def objective(model, predicted_p, predicted_e, target_p, horizon_indices, power_scale,
              energy_scales, lambda_energy=1., lambda_consistency=1.):
    target_e = target_p.cumsum(-1)[:, horizon_indices] / 3600
    e = predicted_e[:, horizon_indices]
    terms = {}
    if predicted_p is not None:
        terms["power"] = ((predicted_p - target_p) / power_scale).square().mean()
    terms["energy"] = ((e - target_e) / energy_scales).square().mean()
    if model.variant in "CD":
        integrated = predicted_p.cumsum(-1)[:, horizon_indices] / 3600
        terms["consistency"] = ((e - integrated) / energy_scales).square().mean()
    if model.variant == "A":
        return terms["power"], terms
    if model.variant == "B":
        return terms["energy"], terms
    loss = terms["power"] + lambda_energy * terms["energy"]
    if model.variant == "D":
        loss = loss + lambda_consistency * terms["consistency"]
    return loss, terms
