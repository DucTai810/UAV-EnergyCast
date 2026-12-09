"""Offline simulated energy thresholds; no battery health/safety model."""
import numpy as np


def budget_confusion(spent,true_future,predicted_future,budget,reserve,fixed_remaining=False):
    spent,true_future,predicted_future=map(lambda v:np.asarray(v,float),(spent,true_future,predicted_future))
    if spent.shape!=true_future.shape or spent.shape!=predicted_future.shape or budget<=0 or not 0<=reserve<1:
        raise ValueError('Aligned observations and a positive simulated budget required')
    if not np.isfinite([spent,true_future,predicted_future]).all():raise ValueError('Unknown future energy cannot become a negative label')
    margin=budget*(1-reserve)-spent
    eligible=margin>0 # Already exhausted budgets are reported separately.
    truth=true_future>margin
    alarm=(budget-spent<=.2*budget) if fixed_remaining else predicted_future>margin
    tp=int((eligible&truth&alarm).sum());fp=int((eligible&~truth&alarm).sum())
    fn=int((eligible&truth&~alarm).sum());tn=int((eligible&~truth&~alarm).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,eligible_origins=int(eligible.sum()),already_exhausted_origins=int((~eligible).sum()))


def ratios(counts):
    tp,fp,fn,tn=(counts[k] for k in ('tp','fp','fn','tn'))
    return dict(recall=tp/(tp+fn) if tp+fn else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,
        false_alarm_rate=fp/(fp+tn) if fp+tn else np.nan,miss_rate=fn/(fn+tp) if fn+tp else np.nan,
        alert_rate=(tp+fp)/(tp+fp+fn+tn) if tp+fp+fn+tn else np.nan)
