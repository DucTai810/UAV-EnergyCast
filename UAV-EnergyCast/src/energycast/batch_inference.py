"""Batch equivalent of the verified common-feature prefix predictor."""
import numpy as np
import torch
from torch.nn import functional as F

from .common_inference import CommonReliableEnsemble


class CommonBatchEnsemble(CommonReliableEnsemble):
    def predict_windows(self,x,batch_size=256):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=3 or x.shape[1:]!=(self.config["lookback_s"],3) or not len(x):
            raise ValueError("A nonempty batch of 30x3 observed windows is required")
        if not np.isfinite(x).all() or (x[:,:,0]<0).any():
            raise ValueError("Invalid or insufficient observed history")
        outputs={key:[] for key in ("power_w","energy_wh","power_quantiles_w","energy_quantiles_wh")}
        hidx=np.asarray(self.config["horizons_s"])-1
        with torch.inference_mode():
            for begin in range(0,len(x),batch_size):
                raw=x[begin:begin+batch_size]
                scaled=((raw-self.mean).astype(np.float32)/self.scale).astype(np.float32)
                xb=torch.from_numpy(scaled); last=torch.from_numpy(raw[:,-1,0].copy())[:,None]
                sums=None
                for point,head in zip(self.points,self.heads):
                    z=point.encoder(xb.transpose(1,2))[:,:,-1]
                    base=(last/self.pscale).clamp_min(1e-6)
                    inverse=base+torch.log(-torch.expm1(-base))
                    p=F.softplus(inverse+point.power_head(z))*self.pscale
                    e=p.cumsum(-1)/3600
                    pq,eq=head(z,p,e,self.pscale,self.escale)
                    values=(p,e,pq[:,hidx],eq)
                    sums=[v/3 for v in values] if sums is None else [a+v/3 for a,v in zip(sums,values)]
                for key,value in zip(outputs,sums): outputs[key].append(value.numpy())
        return {key:np.concatenate(values) for key,values in outputs.items()}

    def energy_interval90(self,prediction):
        quantiles=prediction["energy_quantiles_wh"]
        records=[r for r in self.calibration if r["target"]=="energy" and r["method"]=="CQR" and
                 r["nominal_coverage"]==.9 and r["mode"]=="one_anchor_per_flight"]
        if len(records)!=1: raise ValueError("Missing source-flight calibration")
        correction=np.asarray(records[0]["correction"])
        return np.maximum(0,quantiles[:,:,0]-correction),quantiles[:,:,4]+correction
