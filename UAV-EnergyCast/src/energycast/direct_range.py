"""Established split-conformal residual tools for the conditional range task.

No exchangeability or physical endurance guarantee is asserted by this module.
"""
import math
import numpy as np


def finite_sample_quantile(scores,coverage):
    a=np.asarray(scores,float);a=a[np.isfinite(a)]
    if not 0<coverage<1:raise ValueError('Coverage must be between zero and one')
    rank=int(math.ceil((len(a)+1)*coverage))
    return float(np.partition(a,rank-1)[rank-1]) if 1<=rank<=len(a) else float('inf')


def calibration_record(prediction,truth,method,coverage,floor=10.):
    p,y=np.asarray(prediction,float),np.asarray(truth,float)
    good=np.isfinite(p)&np.isfinite(y)&(p>=0)&(y>=0)
    scale=np.maximum(p[good],floor) if method=='prediction_scaled' else np.ones(good.sum())
    if method not in ['absolute','prediction_scaled']:raise ValueError('Unknown method')
    return dict(method=method,coverage=coverage,n=int(good.sum()),scale_floor_m=floor,
        two_sided_q=finite_sample_quantile(abs(p[good]-y[good])/scale,coverage),
        one_sided_q=finite_sample_quantile(np.maximum(0,p[good]-y[good])/scale,coverage))


def range_bounds(prediction,record):
    p=np.asarray(prediction,float)
    scale=np.maximum(p,record['scale_floor_m']) if record['method']=='prediction_scaled' else np.ones_like(p)
    lo=np.maximum(0,p-record['two_sided_q']*scale);hi=p+record['two_sided_q']*scale
    lower=np.maximum(0,p-record['one_sided_q']*scale)
    invalid=~np.isfinite(p)|(p<0)
    return tuple(np.where(invalid,np.nan,x) for x in [lo,hi,lower])
