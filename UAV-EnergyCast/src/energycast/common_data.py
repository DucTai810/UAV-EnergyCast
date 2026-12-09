"""Three physically comparable observed channels, with pinned remote records."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Windows, validate_split
from .remote_data import read_memory

COMMON_FEATURES = ("power_w", "speed_mps", "acceleration_mps2")
REMOTE_COLUMNS = ("flight", "time", "power", "velocity_x", "velocity_y", "velocity_z",
                  "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z")


def canonical_common(frame: pd.DataFrame, max_staleness_s=.6) -> pd.DataFrame:
    """Causal 1 Hz norm features; no coordinate alignment or gravity subtraction.

    Both vector norms preserve units and are invariant under orthonormal frame
    rotations/sign changes. Sensor definitions/biases can still differ by domain.
    """
    if not set(REMOTE_COLUMNS[1:]).issubset(frame.columns):
        raise ValueError("Actual time/power/velocity/acceleration components are required")
    if max_staleness_s < 0:
        raise ValueError("Negative age tolerance")
    raw = frame[list(REMOTE_COLUMNS[1:])].apply(pd.to_numeric, errors="coerce")
    raw = raw.loc[np.isfinite(raw.time)].copy()
    if raw.empty:
        return pd.DataFrame(columns=["time_s", "source_time_s", *COMMON_FEATURES])
    if (raw.time.diff().dropna() < 0).any():
        raise ValueError("Clock reversal; segment before resampling")
    raw = raw.drop_duplicates("time", keep="first")
    t = raw.time.to_numpy(float)-raw.time.iloc[0]
    grid = np.arange(int(np.floor(t[-1]))+1, dtype=float)
    index = np.searchsorted(t, grid, side="right")-1
    values = np.column_stack((raw.power,
                              np.linalg.norm(raw[["velocity_x", "velocity_y", "velocity_z"]].to_numpy(float), axis=1),
                              np.linalg.norm(raw[["linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"]].to_numpy(float), axis=1)))[index]
    invalid = (grid-t[index] > max_staleness_s) | (values[:,0] < 0) | ~np.isfinite(values[:,0])
    values[invalid] = np.nan
    values[~np.isfinite(values)] = np.nan
    result = pd.DataFrame(values, columns=COMMON_FEATURES)
    result.insert(0, "source_time_s", t[index])
    result.insert(0, "time_s", grid)
    return result


def common_windows(frame, flight_id, lookback=30, horizon=60, stride=5):
    if min(lookback,horizon,stride) < 1:
        raise ValueError("Positive history/horizon/stride required")
    if len(frame)>1 and not np.allclose(np.diff(frame.time_s),1.):
        raise ValueError("A complete 1 Hz time axis including gaps is required")
    values=frame[list(COMMON_FEATURES)].to_numpy(np.float32)
    origin=np.arange(lookback-1,len(values)-horizon,stride)
    bad_x=np.r_[0,np.cumsum(~np.isfinite(values).all(axis=1))]
    bad_y=np.r_[0,np.cumsum(~np.isfinite(values[:,0]))]
    # Only observed input features must be complete. Future kinematics are not
    # inputs or labels, so their availability cannot select forecast windows.
    valid=(bad_x[origin+1]-bad_x[origin-lookback+1] == 0) & (bad_y[origin+horizon+1]-bad_y[origin+1] == 0)
    origin=origin[valid]
    x=np.empty((len(origin),lookback,len(COMMON_FEATURES)),np.float32)
    y=np.empty((len(origin),horizon),np.float32)
    for i,t in enumerate(origin):
        x[i]=values[t-lookback+1:t+1]
        y[i]=values[t+1:t+horizon+1,0]
    return Windows(x,y,np.full(len(origin),flight_id),frame.time_s.to_numpy()[origin])


def combine_windows(items):
    items=[w for w in items if len(w.x)]
    if not items:
        raise ValueError("No eligible real-data windows")
    return Windows(*[np.concatenate([getattr(w,k) for w in items]) for k in ("x","y","flight_id","origin_s")])


def pinned_mdFA_records(provenance_path: Path):
    provenance=json.loads(provenance_path.read_text(encoding="utf-8"))
    flights={}
    for entry in provenance["files"]:
        data=read_memory(entry["url"],byte_limit=128*1024*1024,expected_size=entry["bytes"],timeout_s=60)
        if hashlib.sha256(data).hexdigest()!=entry["sha256"]:
            raise ValueError("Pinned remote CSV content changed")
        blob=hashlib.sha1()
        blob.update(f"blob {len(data)}\0".encode()); blob.update(data)
        if blob.hexdigest()!=entry["git_blob_sha1"]:
            raise ValueError("Pinned Git blob verification failed")
        df=pd.read_csv(io.BytesIO(data),usecols=list(REMOTE_COLUMNS))
        for identity,group in df.groupby("flight",sort=False):
            if not float(identity).is_integer():
                raise ValueError("Invalid flight identifier")
            flight=f"MDFA_M100_{int(identity)}"
            values=group[list(REMOTE_COLUMNS[1:])].to_numpy(dtype="<f8")
            digest=hashlib.sha256(values.tobytes()).hexdigest()
            if flight in flights and flights[flight]["fingerprint"]!=digest:
                raise ValueError("Conflicting duplicate flight data")
            flights[flight]=dict(frame=group.reset_index(drop=True),fingerprint=digest,source_file=entry["path"])
        print(f"Verified and read pinned remote CSV in RAM: {entry['path']}",flush=True)
    return flights,provenance


def remote_split(flight_ids, fingerprints, seed=42):
    """Flight split before windows: one known M100 airframe, no invented scenarios."""
    table=pd.DataFrame(dict(flight_id=sorted(flight_ids)))
    table["sha256"]=table.flight_id.map(fingerprints)
    if table.sha256.duplicated().any():
        raise ValueError("Duplicate remote flight content must be reconciled before splitting")
    n=len(table)
    if n<10:
        raise ValueError("Too few independent flights for four disjoint partitions")
    order=np.random.default_rng(seed).permutation(n)
    nv,nc,nt=round(.15*n),round(.1*n),round(.15*n)
    sizes=[n-nv-nc-nt,nv,nc,nt]
    table["split"]=""
    begin=0
    for name,size in zip(("train","validation","calibration","test"),sizes):
        table.loc[order[begin:begin+size],"split"]=name
        begin+=size
    table["uav_id"]="M100_MDFA"
    table["dataset"]="MDFA_M100_derivative"
    validate_split(table)
    return table
