"""Frozen-backbone direct power/energy quantiles and flight-unit calibration."""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .uncertainty import finite_sample_quantile


class GRUMean(nn.Module):
    def __init__(self, features=3, horizon=60, channels=24, dropout=.1):
        super().__init__()
        self.gru=nn.GRU(features,channels,num_layers=2,batch_first=True,dropout=dropout)
        self.head=nn.Linear(channels,horizon)
        nn.init.normal_(self.head.weight,std=.01); nn.init.zeros_(self.head.bias)

    def forward(self,x,last_power_w,power_scale_w):
        encoded,_=self.gru(x)
        anchor=(last_power_w[:,None]/power_scale_w).clamp_min(1e-6)
        anchor=anchor+torch.log(-torch.expm1(-anchor))
        p=F.softplus(anchor+self.head(encoded[:,-1]))*power_scale_w
        return p,p.cumsum(-1)/3600


class FrozenQuantiles(nn.Module):
    """Direct quantiles; cumulative energy quantiles are NOT power-quantile sums.

    The point model remains fixed. Quantiles are sorted along quantile level;
    energy quantile functions are also nondecreasing in the horizon. They are
    conditional marginal functions, not a model of joint predictive trajectories.
    """
    def __init__(self, channels=24,horizon=60,horizons=(1,5,10,30,60),levels=(.05,.1,.5,.9,.95)):
        super().__init__()
        self.horizon,self.horizons,self.levels=horizon,tuple(horizons),tuple(levels)
        self.power=nn.Linear(channels,horizon*len(levels))
        self.energy=nn.Linear(channels,len(horizons)*len(levels))
        z=torch.tensor([-1.644854,-1.281552,0.,1.281552,1.644854])
        if len(levels)!=5 or not np.allclose(levels,[.05,.1,.5,.9,.95]):
            raise ValueError("This head expects the prespecified five quantiles")
        for head,count in ((self.power,horizon),(self.energy,len(horizons))):
            nn.init.normal_(head.weight,std=.005)
            with torch.no_grad():
                head.bias.copy_(z.repeat(count)*.25)

    def forward(self,embedding,point_p,point_e,power_scale,energy_scales):
        # Explicit detach prevents a quantile training step from moving point
        # means or the shared temporal backbone after source validation selection.
        z=embedding.detach()
        pq=point_p.detach()[...,None]+self.power(z).reshape(-1,self.horizon,len(self.levels))*power_scale
        pq=pq.clamp_min(0).sort(dim=-1).values
        baseline=point_e.detach()[:,np.array(self.horizons)-1,None]
        eq=baseline+self.energy(z).reshape(-1,len(self.horizons),len(self.levels))*energy_scales[None,:,None]
        eq=eq.clamp_min(0).sort(dim=-1).values
        eq=torch.cummax(eq,dim=1).values
        return pq,eq


def pinball(predicted,truth,levels,scale):
    q=torch.as_tensor(levels,device=predicted.device,dtype=predicted.dtype)
    residual=(truth[...,None]-predicted)/scale
    return torch.maximum(q*residual,(q-1)*residual).mean()


def flight_anchor_indices(flight_ids,origins,seed=731):
    """One deterministic pseudo-uniform eligible origin per flight, labels unused."""
    indices=[]
    for flight in np.unique(flight_ids):
        locations=np.flatnonzero(flight_ids==flight)
        locations=locations[np.argsort(origins[locations],kind="stable")]
        digest=hashlib.sha256(f"{seed}|{flight}".encode()).digest()
        indices.append(locations[int.from_bytes(digest[:8],"big")%len(locations)])
    return np.array(indices,dtype=int)


def fit_cqr(lower,upper,truth,flight_ids,origins,alpha,mode,anchor_seed=731):
    """Separate correction per horizon, based on independent flight units.

    We only expand (negative corrections are clamped to zero). Nominal target
    differs between random-origin-per-flight and simultaneous-whole-flight modes.
    No coverage guarantee is claimed for nonexchangeable/domain-shifted flights.
    """
    if lower.shape!=upper.shape or lower.shape!=truth.shape or len(truth)!=len(flight_ids):
        raise ValueError("CQR arrays must align")
    if (lower>upper).any():
        raise ValueError("Ordered input quantiles required")
    scores=np.maximum(lower-truth,truth-upper)
    if mode=="one_anchor_per_flight":
        scores=scores[flight_anchor_indices(flight_ids,origins,anchor_seed)]
    elif mode=="flight_max":
        scores=np.stack([scores[flight_ids==flight].max(axis=0) for flight in np.unique(flight_ids)])
    else:
        raise ValueError("Unknown calibration unit")
    return np.array([max(0.,finite_sample_quantile(scores[:,i],alpha)) for i in range(scores.shape[1])])


def expand_intervals(lower,upper,correction):
    return np.maximum(0,lower-correction),upper+correction
