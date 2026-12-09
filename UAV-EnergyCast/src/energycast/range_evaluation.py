"""Flight-level summaries for recorded outcomes; keeps censoring explicit."""
import numpy as np
import pandas as pd


def error_summary(prediction,truth,eligible=None):
    p=np.asarray(prediction,float);t=np.asarray(truth,float)
    mask=np.isfinite(p)&np.isfinite(t)
    if eligible is not None:mask &= eligible
    n=int(mask.sum());error=p[mask]-t[mask]
    if not n:return dict(n=0,mae=np.nan,rmse=np.nan,median_absolute_error=np.nan,
        relative_absolute_error=np.nan,overestimation_rate=np.nan,underestimation_rate=np.nan,optimistic_error_mean=np.nan)
    positive=np.maximum(error,0)
    return dict(n=n,mae=float(np.abs(error).mean()),rmse=float(np.sqrt(np.square(error).mean())),
        median_absolute_error=float(np.median(np.abs(error))),
        relative_absolute_error=float(np.abs(error).sum()/np.abs(t[mask]).sum()) if np.abs(t[mask]).sum()>1e-12 else np.nan,
        overestimation_rate=float((error>1e-8).mean()),underestimation_rate=float((error< -1e-8).mean()),
        optimistic_error_mean=float(positive.mean()))


def distribution_table(frame,keys,metrics):
    rows=[]
    for key,g in frame.groupby(keys,dropna=False):
        base=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
        for metric in metrics:
            x=g[metric].to_numpy(float);x=x[np.isfinite(x)]
            if not len(x):continue
            rows.append(dict(**base,metric=metric,n_flights=len(x),mean=float(x.mean()),
                std=float(x.std(ddof=1)) if len(x)>1 else 0.,median=float(np.median(x)),
                q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75))))
    return pd.DataFrame(rows)


def paired_table(frame,keys,metrics,reference='MovingAverage',replicates=2000,seed=83):
    rng=np.random.default_rng(seed);rows=[]
    for key,g in frame.groupby(keys,dropna=False):
        control=g[g.model==reference].set_index('flight_id')
        if control.empty:continue
        for model,m in g.groupby('model'):
            if model==reference:continue
            m=m.set_index('flight_id');ids=m.index.intersection(control.index)
            for metric in metrics:
                delta=(m.loc[ids,metric]-control.loc[ids,metric]).to_numpy(float);delta=delta[np.isfinite(delta)]
                if not len(delta):continue
                bs=np.mean(rng.choice(delta,size=(replicates,len(delta))),axis=1)
                rows.append(dict(zip(keys,key if isinstance(key,tuple) else (key,)),model=model,reference=reference,
                    metric=metric,n_paired_flights=len(delta),difference=float(delta.mean()),
                    ci95_low=float(np.quantile(bs,.025)),ci95_high=float(np.quantile(bs,.975)),
                    multiplicity='Exploratory unadjusted',resampling_unit='flight'))
    return pd.DataFrame(rows)
