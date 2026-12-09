"""Portable point inference from a completed, source-validation-locked study."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .adaptive_models import make_adaptive,window_transform_numpy
from .common_data import COMMON_FEATURES
from .data import sha256


class AdaptivePointPredictor:
    def __init__(self,project,direction,experiment_id="EXP18_causal_normalization_ablation_v1",selection_experiment_id=None):
        self.project=Path(project); self.direction=direction; self.experiment_id=experiment_id
        root=self.project/"results"/experiment_id
        manifest=json.loads((root/"manifest.json").read_text())
        if sha256(root/"selection_lock.json")!=manifest["selection_lock_sha256"]: raise ValueError("Selection lock changed")
        lock=json.loads((root/"selection_lock.json").read_text())
        self.selection=lock["directions"][direction]; self.config=manifest["config"]
        self.parent_experiment_id=experiment_id
        if selection_experiment_id is not None:
            selected_root=self.project/"results"/selection_experiment_id
            selected_manifest=json.loads((selected_root/"manifest.json").read_text())
            if selected_manifest["parent_experiment"]!=experiment_id: raise ValueError("Wrong parent point experiment")
            if sha256(selected_root/"selection_lock.json")!=selected_manifest["selection_lock_sha256"]: raise ValueError("Proxy selection lock changed")
            selected_lock=json.loads((selected_root/"selection_lock.json").read_text())
            if selected_lock["parent_selection_lock_sha256"]!=sha256(root/"selection_lock.json"): raise ValueError("Parent/proxy checkpoint pairing changed")
            self.selection=selected_lock["directions"][direction]; self.experiment_id=selection_experiment_id
        self.candidate=self.selection["selected_candidate"]; self.weight=self.selection["blend_weight"]
        self.members=[]; self.linear=None
        stats=json.loads((root/direction/"source_training_statistics.json").read_text())
        self.stats={k:np.asarray(v) if isinstance(v,list) else v for k,v in stats.items()}
        records=[r for r in lock["checkpoints"] if r["direction"]==direction]
        if self.candidate.endswith("_ensemble"):
            variant=self.candidate.removesuffix("_ensemble")
            for seed in self.config["training_seeds"]:
                record=next(r for r in records if r["model"]==variant and r["seed"]==seed)
                path=self.project/record["checkpoint"]
                if sha256(path)!=record["checkpoint_sha256"]: raise ValueError("Point checkpoint changed")
                ck=torch.load(path,map_location="cpu",weights_only=True)
                model=make_adaptive(ck["config"],variant,ck["source_mean"],ck["source_std"],ck["window_floor"],ck["power_scale_w"])
                model.load_state_dict(ck["state_dict"]); model.eval(); self.members.append(model)
        elif self.candidate in ("GlobalRidge","WindowRidge"):
            record=next(r for r in records if r["model"]==self.candidate)
            path=self.project/record["checkpoint"]
            if sha256(path)!=record["checkpoint_sha256"]: raise ValueError("Linear checkpoint changed")
            with np.load(path) as values: self.linear={k:values[k].copy() for k in ("coef","intercept")}
        elif self.candidate!="MovingAverage": raise ValueError("Unsupported selected model")

    def predict_windows(self,raw):
        # pandas may expose read-only NumPy views; keep tensor inputs writable.
        raw=np.array(raw,dtype=np.float32,copy=True,order="C")
        if raw.ndim!=3 or raw.shape[1:]!=(self.config["lookback_s"],3) or not len(raw): raise ValueError("Expected nonempty 30x3 observed windows")
        if not np.isfinite(raw).all() or (raw[:,:,0]<0).any(): raise ValueError("Insufficient observed telemetry")
        mean=raw[:,:,0].mean(axis=1)
        ma=np.repeat(mean[:,None],max(self.config["horizons_s"]),axis=1)
        if self.members:
            values=[]
            with torch.inference_mode():
                for member in self.members:
                    chunks=[]
                    for start in range(0,len(raw),768): chunks.append(member(torch.from_numpy(raw[start:start+768]))[0].numpy())
                    values.append(np.concatenate(chunks))
            p=np.mean(values,axis=0)
        elif self.linear is not None:
            if self.candidate=="WindowRidge": x,base,scale=window_transform_numpy(raw,self.stats["floor"])
            else:
                x=((raw-self.stats["mean"])/self.stats["std"]).astype(np.float32)
                base=raw[:,:,0].astype(float).mean(axis=1); scale=np.full(len(raw),self.stats["ps"])
            delta=x.reshape(len(x),-1)@self.linear["coef"].T+self.linear["intercept"]
            p=np.maximum(0,base[:,None]+scale[:,None]*delta).astype(np.float32)
        else: p=ma
        p=(1-self.weight)*ma+self.weight*p
        return p,p.cumsum(axis=1)/3600

    def predict(self,frame,origin_s):
        observed=frame.loc[frame.time_s<=origin_s].iloc[-self.config["lookback_s"]:]
        if len(observed)<self.config["lookback_s"]: raise ValueError("Waiting for sufficient history")
        if float(observed.time_s.iloc[-1])!=float(origin_s) or not np.allclose(np.diff(observed.time_s),1.):
            raise ValueError("Consecutive 1 Hz history ending at origin is required")
        if "source_time_s" in observed:
            age=observed.time_s-observed.source_time_s
            if not np.isfinite(age).all() or (age< -1e-9).any() or (age>.6+1e-9).any(): raise ValueError("Stale or future source timestamp")
        p,e=self.predict_windows(observed[list(COMMON_FEATURES)].to_numpy(np.float32)[None])
        return dict(experiment_id=self.experiment_id,parent_experiment_id=self.parent_experiment_id,direction=self.direction,source_mode="software_telemetry_replay",
            origin_s=float(origin_s),power_w=p[0].tolist(),energy_wh=e[0].tolist(),
            forecast_time_s=(float(origin_s)+np.arange(1,61)).tolist(),selected_candidate=self.candidate,
            blend_weight=self.weight,selection_source=self.selection["selection_source"],available_battery_energy_wh=None,
            calibrated_intervals=None,uncertainty_status="Not calibrated for these point weights",real_flight_deployment=False)
