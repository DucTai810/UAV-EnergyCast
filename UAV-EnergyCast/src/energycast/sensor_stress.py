"""Explicit synthetic corruption of observed telemetry, never future labels."""
import hashlib
import numpy as np

from .common_data import COMMON_FEATURES


def corrupt_observations(frame,flight_id,kind,value,seed,source_std,dropout_start=60,dropout_duration=10):
    result=frame.copy(deep=True)
    data=frame[list(COMMON_FEATURES)].to_numpy(float).copy()
    # Nested severity levels use identical base random numbers for paired tests.
    digest=hashlib.sha256(f"{flight_id}|{kind}|{seed}".encode()).digest()
    rng=np.random.default_rng(int.from_bytes(digest[:8],"big"))
    if kind=="gaussian":
        data=np.maximum(0,data+rng.normal(size=data.shape)*np.asarray(source_std)[None,:]*value)
    elif kind=="missing": data[rng.random(len(data))<value]=np.nan
    elif kind=="unflagged_delay":
        delay=int(value); original=data.copy(); data[:delay]=np.nan; data[delay:]=original[:-delay]
    elif kind=="flagged_delay":
        if value>.6: data[:]=np.nan
    elif kind=="downsample": data[np.arange(len(data))%int(value)!=0]=np.nan
    elif kind=="dropout":
        time=frame.time_s.to_numpy(); data[(time>=dropout_start)&(time<dropout_start+dropout_duration)]=np.nan
    elif kind!="clean": raise ValueError("Unknown sensor stress")
    result.loc[:,list(COMMON_FEATURES)]=data
    return result


def observed_windows_at_origins(frame,origins,lookback=30):
    times=frame.time_s.to_numpy(float)
    if len(times)>1 and not np.allclose(np.diff(times),1.): raise ValueError("A complete 1 Hz axis is required")
    indices=np.searchsorted(times,origins)
    if (indices>=len(times)).any() or (indices<lookback-1).any() or not np.array_equal(times[indices],origins):
        raise ValueError("Origins do not align with observed grid")
    values=frame[list(COMMON_FEATURES)].to_numpy(np.float32)
    x=np.stack([values[i-lookback+1:i+1] for i in indices])
    valid=np.isfinite(x).all(axis=(1,2))&(x[:,:,0]>=0).all(axis=1)
    return x,valid
