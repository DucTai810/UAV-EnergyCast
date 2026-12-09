"""Direct physical-unit quantiles and explicit flight-unit scaled CQR."""
import numpy as np
import torch
from torch import nn

from .probabilistic import flight_anchor_indices
from .uncertainty import finite_sample_quantile


class AdaptiveQuantiles(nn.Module):
    def __init__(self,channels=24,horizon=60,horizons=(1,5,10,30,60),levels=(.05,.1,.5,.9,.95)):
        super().__init__()
        if tuple(levels)!=(.05,.1,.5,.9,.95): raise ValueError("Five prespecified quantiles required")
        self.horizon,self.horizons,self.levels=horizon,tuple(horizons),tuple(levels)
        self.power=nn.Linear(channels,horizon*len(levels))
        self.energy=nn.Linear(channels,len(horizons)*len(levels))
        offsets=torch.tensor([-1.644854,-1.281552,0.,1.281552,1.644854])*.25
        for layer,count in ((self.power,horizon),(self.energy,len(horizons))):
            nn.init.normal_(layer.weight,std=.005)
            with torch.no_grad(): layer.bias.copy_(offsets.repeat(count))

    def forward(self,embedding,point_power,point_energy,power_scale,energy_scale):
        # Gradients must never reach fixed point members or their embeddings.
        z=embedding.detach(); ps=power_scale.detach().reshape(-1,1,1); es=energy_scale.detach()[:,:,None]
        pq=point_power.detach()[:,:,None]+self.power(z).reshape(-1,self.horizon,len(self.levels))*ps
        eq=point_energy.detach()[:,np.asarray(self.horizons)-1,None]+self.energy(z).reshape(-1,len(self.horizons),len(self.levels))*es
        pq=pq.clamp_min(0).sort(dim=-1).values
        eq=eq.clamp_min(0).sort(dim=-1).values.cummax(dim=1).values
        return pq,eq


def fit_scaled_cqr(lower,upper,truth,scale,flights,origins,alpha,unit,anchor_seed=731):
    arrays=[np.asarray(x,float) for x in (lower,upper,truth,scale)]
    lower,upper,truth,scale=arrays
    if any(a.shape!=truth.shape for a in arrays) or truth.ndim!=2 or len(flights)!=len(truth) or len(origins)!=len(truth):
        raise ValueError("Aligned two-dimensional calibration arrays required")
    if not all(np.isfinite(a).all() for a in arrays) or (scale<=0).any() or (lower>upper).any():
        raise ValueError("Finite ordered bounds and positive observed scales required")
    scores=np.maximum(lower-truth,truth-upper)/scale
    if unit=="one_anchor_per_flight":
        selected=flight_anchor_indices(flights,origins,anchor_seed); units=scores[selected]
    elif unit=="flight_max":
        selected=None; units=np.stack([scores[flights==f].max(axis=0) for f in np.unique(flights)])
    else: raise ValueError("Unknown calibration unit")
    correction=np.asarray([max(0.,finite_sample_quantile(units[:,j],alpha)) for j in range(units.shape[1])])
    return correction,units,selected


def calibrated_bounds(lower,upper,scale,correction,quantity):
    lower=np.maximum(0,np.asarray(lower)-np.asarray(scale)*np.asarray(correction))
    upper=np.asarray(upper)+np.asarray(scale)*np.asarray(correction)
    if quantity=="energy":
        # Only enlarge: preserves every previously covered value at each h.
        lower=np.minimum.accumulate(lower[:,::-1],axis=1)[:,::-1]
        upper=np.maximum.accumulate(upper,axis=1)
    elif quantity!="power": raise ValueError("Expected power or energy")
    return lower,upper


def wilson_interval(successes,n,z=1.959963984540054):
    if not 0<=successes<=n or n<1: raise ValueError("Nonempty binomial counts required")
    p=successes/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,center-radius),min(1.,center+radius)
