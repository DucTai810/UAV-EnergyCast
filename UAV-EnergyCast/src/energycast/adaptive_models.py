"""Past-window normalization and differentiable moving-average residual heads.

These are experimental ablations, not a reproduction of the full RevIN method.
Only input-window statistics enter inference; energy is always integrated in Wh.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import ResidualBlock


VARIANTS=("global_anchor","window_anchor","global_residual","window_residual")


def window_transform_numpy(x, floor):
    values=np.asarray(x,dtype=np.float64)
    mean=values.mean(axis=1,keepdims=True)
    scale=np.maximum(values.std(axis=1,keepdims=True),np.asarray(floor)[None,None,:])
    return ((values-mean)/scale).astype(np.float32),mean[:,0,0],scale[:,0,0]


class AdaptiveEnergyCast(nn.Module):
    def __init__(self,variant,mean,std,floor,power_scale,channels=24,dilations=(1,2,4,8),kernel=3,dropout=.1,temperature=.02,horizon=60):
        super().__init__()
        if variant not in VARIANTS or temperature<=0 or power_scale<=0:
            raise ValueError("Invalid ablation settings")
        if len(mean)!=3 or len(std)!=3 or len(floor)!=3 or min(std)<=0 or min(floor)<=0:
            raise ValueError("Three positive-scale common features are required")
        self.variant,self.temperature=variant,float(temperature)
        self.register_buffer("source_mean",torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer("source_std",torch.as_tensor(std,dtype=torch.float32))
        self.register_buffer("window_floor",torch.as_tensor(floor,dtype=torch.float32))
        self.register_buffer("power_scale",torch.tensor(float(power_scale),dtype=torch.float32))
        self.encoder=nn.Sequential(nn.Conv1d(3,channels,1),*[ResidualBlock(channels,kernel,d,dropout) for d in dilations])
        self.power_head=nn.Linear(channels,horizon)
        nn.init.normal_(self.power_head.weight,std=.01); nn.init.zeros_(self.power_head.bias)

    def transform(self,raw):
        if raw.ndim!=3 or raw.shape[-1]!=3:
            raise ValueError("Expected batch/history/three observed features")
        if self.variant.startswith("window"):
            mean=raw.mean(dim=1,keepdim=True)
            scale=torch.maximum(raw.var(dim=1,unbiased=False,keepdim=True).sqrt(),self.window_floor[None,None,:])
            return (raw-mean)/scale,scale[:,0,0,None]
        return (raw-self.source_mean)/self.source_std,self.power_scale.expand(len(raw),1)

    def forward(self,raw):
        x,scale=self.transform(raw)
        delta=self.power_head(self.encoder(x.transpose(1,2))[:,:,-1])
        if self.variant.endswith("anchor"):
            base=(raw[:,-1,0,None]/scale).clamp_min(1e-6)
            inverse=base+torch.log(-torch.expm1(-base))
            power=F.softplus(inverse+delta)*scale
        else:
            base=raw[:,:,0].mean(dim=1,keepdim=True)
            # A smooth physical-unit rectifier has derivative scale/2 at zero.
            # It avoids the ~1e-6*scale gradient of inverse-softplus anchoring.
            power=self.temperature*scale*F.softplus((base/scale+delta)/self.temperature)
        return power,power.cumsum(dim=-1)/3600.


def make_adaptive(config,variant,mean,std,floor,power_scale):
    return AdaptiveEnergyCast(variant,mean,std,floor,power_scale,channels=config["channels"],
        dilations=config["dilations"],kernel=config["kernel_size"],dropout=config["dropout"],
        temperature=config["positive_output_temperature_fraction"],horizon=max(config["horizons_s"]))
