"""Matched A-E controls on the unchanged EXP24 StandardTCN backbone.

Direct energy uses a second, independent monotone cumulative-increment readout.
Its increments are latent energy parameters, not the reported power forecast.
Only C/D therefore have a nonredundant power/energy consistency residual.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .benchmark_models import BenchmarkMean


class ConsistencyControl(BenchmarkMean):
    def __init__(self, variant, config, floor, condition):
        if variant not in ('A','B','C','D','E'):
            raise ValueError('Unknown physical consistency control')
        super().__init__('StandardTCN',floor,config['lookback_s'],max(config['horizons_s']),
            condition['channels'],config['dropout'],config['positive_output_temperature_fraction'])
        self.variant=variant
        self.power_only_features=condition['features']==['power_w']
        if variant in ('B','C','D'):
            self.energy_head=nn.Linear(condition['channels'],self.horizon)
            nn.init.normal_(self.energy_head.weight,std=.01)
            nn.init.zeros_(self.energy_head.bias)
        if variant=='B':
            # No unused trainable power readout in the energy-only control.
            del self.head

    def forward(self,raw):
        if raw.ndim!=3 or raw.shape[1:]!=(self.lookback,3):
            raise ValueError('Expected batch / declared history / 3 observed channels')
        if self.power_only_features:
            raw=raw.clone();raw[:,:,1:]=0
        mean=raw.mean(1,keepdim=True)
        scale=torch.maximum(raw.var(1,unbiased=False,keepdim=True).sqrt(),self.floor[None,None])
        latent=self.core(((raw-mean)/scale).transpose(1,2))[:,:,-1]
        s=scale[:,0,0,None];base=mean[:,0,0,None]
        def positive(delta):
            return self.temperature*s*F.softplus((base/s+delta)/self.temperature)
        power=None if self.variant=='B' else positive(self.head(latent))
        if self.variant in ('B','C','D'):
            energy=positive(self.energy_head(latent)).cumsum(-1)/3600.
        else:
            energy=power.cumsum(-1)/3600.
        return power,energy


def consistency_objective(power,energy,truth,variant,ps,es,hidx,lambda_energy=1.,lambda_consistency=1.):
    truth_energy=truth.cumsum(-1)[:,hidx]/3600.
    energy_loss=((energy[:,hidx]-truth_energy)/es).square().mean()
    if variant=='B': return energy_loss
    power_loss=((power-truth)/ps).square().mean()
    if variant=='A': return power_loss
    value=power_loss+lambda_energy*energy_loss
    if variant=='D':
        value=value+lambda_consistency*((energy[:,hidx]-power.cumsum(-1)[:,hidx]/3600.)/es).square().mean()
    return value


def direct_energy_score(y,energy,flight_ids,hidx,es):
    true=np.cumsum(y,axis=-1)[:,hidx]/3600.
    return float(np.mean([np.mean(np.abs(energy[flight_ids==f][:,hidx]-true[flight_ids==f])/es)
        for f in np.unique(flight_ids)]))
