"""Strictly matured, per-flight feedback; guarantees are not borrowed from ACI."""
from collections import deque
import math
import numpy as np


class DelayedCalibrator:
    def __init__(self,horizon,source_correction,adaptive=False,window=100,minimum=20,gamma=.01):
        self.horizon=horizon;self.initial=source_correction;self.adaptive=adaptive
        self.scores=deque(maxlen=window);self.minimum=minimum;self.gamma=gamma;self.alpha=.1
        self.pending=deque();self.feedback=[];self.last_now=-math.inf

    def release(self,now,outcome):
        if now<self.last_now:raise ValueError('Reset calibrator before seeking backwards')
        self.last_now=now
        while self.pending and self.pending[0]['ready']<=now:
            item=self.pending.popleft();truth=outcome(item['origin'],self.horizon)
            if truth is None or not np.isfinite(truth):continue
            score=max(item['raw_low']-truth,truth-item['raw_high'])/item['scale']
            self.scores.append(float(score))
            miss=float(truth<item['issued_low'] or truth>item['issued_high'])
            if self.adaptive:self.alpha=float(np.clip(self.alpha+self.gamma*(.1-miss),.01,.5))
            self.feedback.append(dict(origin=item['origin'],available_at=item['ready'],used_at=now))

    def predict(self,origin,raw_low,raw_high,scale):
        if origin<self.last_now:raise ValueError('Noncausal issue order')
        if not np.isfinite([raw_low,raw_high,scale]).all() or scale<=0 or raw_low>raw_high:
            raise ValueError('Invalid raw quantiles/scale')
        if len(self.scores)<self.minimum:correction=self.initial
        else:
            rank=math.ceil((len(self.scores)+1)*(1-self.alpha))
            correction=float(np.sort(self.scores)[rank-1]) if rank<=len(self.scores) else math.inf
        low=max(0,raw_low-correction*scale);high=max(0,raw_high+correction*scale)
        self.pending.append(dict(origin=origin,ready=origin+self.horizon,raw_low=raw_low,raw_high=raw_high,
            scale=scale,issued_low=low,issued_high=high))
        return low,high
