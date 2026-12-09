"""Matched EXP19 point members, fresh direct quantiles, and locked CQR inference."""
import json
from pathlib import Path

import numpy as np
import torch

from .adaptive_inference import AdaptivePointPredictor
from .adaptive_uncertainty import AdaptiveQuantiles,calibrated_bounds
from .common_data import COMMON_FEATURES
from .data import sha256


def selected_members(project,direction,selection_id="EXP19_source_gain_validation_v1",training_id="EXP18_causal_normalization_ablation_v1"):
    project=Path(project)
    predictor=AdaptivePointPredictor(project,direction,training_id,selection_experiment_id=selection_id)
    if predictor.weight!=1. or predictor.candidate!="window_anchor_ensemble" or len(predictor.members)!=3:
        raise ValueError("This uncertainty protocol requires the exact current EXP19 window-anchor ensemble with weight 1")
    lock=json.loads((project/"results"/training_id/"selection_lock.json").read_text())
    records=[]
    for seed in predictor.config["training_seeds"]:
        record=next(r for r in lock["checkpoints"] if r["direction"]==direction and r["model"]=="window_anchor" and r["seed"]==seed)
        if sha256(project/record["checkpoint"])!=record["checkpoint_sha256"]: raise ValueError("EXP19 member changed")
        records.append(record)
    for model in predictor.members:
        model.eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
    return predictor,records


def member_cache(model,raw,source_energy_scales,batch_size=512):
    raw=np.array(raw,dtype=np.float32,copy=True,order="C")
    if raw.ndim!=3 or raw.shape[1:]!=(30,3) or not len(raw) or not np.isfinite(raw).all() or (raw[:,:,0]<0).any():
        raise ValueError("Finite nonnegative-power observed 30x3 windows required")
    chunks={key:[] for key in ("embedding","point_power","point_energy","power_scale","energy_scale")}
    ratio=torch.as_tensor(source_energy_scales,dtype=torch.float32)/model.power_scale
    # Training a new linear head needs normal no-grad tensors, not inference
    # tensors, so its weight gradients can save the frozen embeddings safely.
    with torch.no_grad():
        for start in range(0,len(raw),batch_size):
            xb=torch.from_numpy(raw[start:start+batch_size])
            p,e=model(xb)
            x,scale=model.transform(xb); z=model.encoder(x.transpose(1,2))[:,:,-1]
            ps=scale[:,0]
            for key,value in zip(chunks,(z,p,e,ps,ps[:,None]*ratio[None,:])): chunks[key].append(value.detach())
    return {key:torch.cat(values) for key,values in chunks.items()}


def head_predictions(head,cache,batch_size=512):
    power=[]; energy=[]; head.eval()
    with torch.inference_mode():
        for start in range(0,len(cache["embedding"]),batch_size):
            s=slice(start,start+batch_size)
            pq,eq=head(cache["embedding"][s],cache["point_power"][s],cache["point_energy"][s],cache["power_scale"][s],cache["energy_scale"][s])
            power.append(pq.numpy()); energy.append(eq.numpy())
    return dict(power_quantiles_w=np.concatenate(power),energy_quantiles_wh=np.concatenate(energy),
        power_w=cache["point_power"].numpy(),energy_wh=cache["point_energy"].numpy(),
        power_scale_w=cache["power_scale"].numpy(),energy_scale_wh=cache["energy_scale"].numpy())


def ensemble_predictions(members):
    first=members[0]
    for member in members[1:]:
        np.testing.assert_allclose(member["power_scale_w"],first["power_scale_w"],rtol=1e-7)
        np.testing.assert_allclose(member["energy_scale_wh"],first["energy_scale_wh"],rtol=1e-7)
    p=np.mean([m["power_w"] for m in members],axis=0)
    return dict(power_w=p,energy_wh=p.cumsum(axis=1)/3600,
        power_quantiles_w=np.mean([m["power_quantiles_w"] for m in members],axis=0),
        energy_quantiles_wh=np.mean([m["energy_quantiles_wh"] for m in members],axis=0),
        power_scale_w=first["power_scale_w"],energy_scale_wh=first["energy_scale_wh"])


def interval_from_record(prediction,record):
    quantity=record["quantity"]; quantiles=prediction[f"{quantity}_quantiles_{'w' if quantity=='power' else 'wh'}"]
    low,high=(1,3) if record["nominal_coverage"]==.8 else (0,4)
    scale=np.repeat(prediction["power_scale_w"][:,None],quantiles.shape[1],axis=1) if quantity=="power" else prediction["energy_scale_wh"]
    if record["score_scale"]=="absolute": scale=np.ones_like(scale)
    return calibrated_bounds(quantiles[:,:,low],quantiles[:,:,high],scale,np.asarray(record["correction"]),quantity)


class EXP19UncertaintyPredictor:
    def __init__(self,project,direction,experiment_id="EXP20_exp19_uncertainty_v1"):
        self.project=Path(project); self.direction=direction; self.experiment_id=experiment_id
        root=self.project/"results"/experiment_id
        manifest=json.loads((root/"manifest.json").read_text()); self.config=manifest["config"]
        for name,key in (("head_selection_lock.json","head_selection_lock_sha256"),("calibration_lock.json","calibration_lock_sha256")):
            if sha256(root/name)!=manifest[key]: raise ValueError("Uncertainty selection/calibration lock changed")
        self.point,self.point_records=selected_members(self.project,direction,self.config["point_selection_experiment"],self.config["point_training_experiment"])
        selection_path=self.project/"results"/self.config["point_selection_experiment"]/"selection_lock.json"
        if sha256(selection_path)!=manifest["point_selection_lock_sha256"]: raise ValueError("EXP19 selection changed")
        head_lock=json.loads((root/"head_selection_lock.json").read_text())
        self.heads=[]; self.energy_scales=[]
        for point_record in self.point_records:
            evidence=next(r for r in head_lock["heads"] if r["direction"]==direction and r["point_seed"]==point_record["seed"])
            path=self.project/evidence["checkpoint"]
            if sha256(path)!=evidence["checkpoint_sha256"]: raise ValueError("Fresh quantile checkpoint changed")
            record=torch.load(path,map_location="cpu",weights_only=True)
            if record["point_sha256"]!=point_record["checkpoint_sha256"] or record["point_selection_lock_sha256"]!=sha256(selection_path):
                raise ValueError("Quantile head is not paired with this EXP19 point member")
            head=AdaptiveQuantiles(channels=record["channels"],horizons=self.config["horizons_s"],levels=self.config["quantiles"])
            head.load_state_dict(record["state_dict"]); head.eval(); self.heads.append(head)
            self.energy_scales.append(record["source_energy_scales_wh"])
        calibration_lock=json.loads((root/"calibration_lock.json").read_text())
        if calibration_lock["head_selection_lock_sha256"]!=manifest["head_selection_lock_sha256"]: raise ValueError("Calibration/head pairing mismatch")
        self.calibration=[r for r in calibration_lock["records"] if r["direction"]==direction]

    def predict_windows(self,raw):
        members=[]
        for point,head,es in zip(self.point.members,self.heads,self.energy_scales): members.append(head_predictions(head,member_cache(point,raw,es)))
        return ensemble_predictions(members)

    def intervals(self,prediction,calibration_domain=None,calibration_unit=None,score_scale=None):
        default=self.config["default_inference"]
        domain=calibration_domain or default["calibration_domain"]; unit=calibration_unit or default["calibration_unit"]
        scale=score_scale or default["score_scale"]
        records=[r for r in self.calibration if r["calibration_domain"]==domain and r["calibration_unit"]==unit and r["score_scale"]==scale]
        if len(records)!=4: raise ValueError("Unknown or incomplete calibration protocol")
        result=[]
        for record in records:
            lo,hi=interval_from_record(prediction,record)
            result.append(dict(quantity=record["quantity"],unit="W" if record["quantity"]=="power" else "Wh",
                nominal_coverage=record["nominal_coverage"],horizons_s=record["horizons_s"],lower=lo,upper=hi,
                calibration_domain=domain,calibration_unit=unit,score_scale=scale,
                calibration_flights=record["n_calibration_flights"],target_recalibration_labels=record["n_calibration_flights"] if domain=="target_recalibration" else 0))
        return result

    def predict(self,frame,origin_s,calibration_domain=None,calibration_unit=None,score_scale=None):
        observed=frame.loc[frame.time_s<=origin_s].iloc[-self.config["lookback_s"]:]
        if len(observed)<self.config["lookback_s"]: raise ValueError("Waiting for sufficient history")
        if float(observed.time_s.iloc[-1])!=float(origin_s) or not np.allclose(np.diff(observed.time_s),1.): raise ValueError("Consecutive one-second history required")
        if "source_time_s" in observed:
            age=observed.time_s-observed.source_time_s
            if not np.isfinite(age).all() or (age< -1e-9).any() or (age>.6+1e-9).any(): raise ValueError("Stale or future telemetry")
        prediction=self.predict_windows(observed[list(COMMON_FEATURES)].to_numpy(np.float32)[None])
        intervals=self.intervals(prediction,calibration_domain,calibration_unit,score_scale)
        for item in intervals: item["lower"]=item["lower"][0].tolist(); item["upper"]=item["upper"][0].tolist()
        return dict(experiment_id=self.experiment_id,point_experiment_id=self.config["point_selection_experiment"],
            direction=self.direction,origin_s=float(origin_s),forecast_time_s=(origin_s+np.arange(1,61)).tolist(),
            power_w=prediction["power_w"][0].tolist(),energy_wh=prediction["energy_wh"][0].tolist(),
            power_quantiles_w=prediction["power_quantiles_w"][0].tolist(),energy_quantiles_wh=prediction["energy_quantiles_wh"][0].tolist(),
            quantile_levels=self.config["quantiles"],energy_quantile_horizons_s=self.config["horizons_s"],calibrated_intervals=intervals,
            quantile_representation="Mean quantile functions, not mixture quantiles; direct energy head",source_mode="software_telemetry_replay",
            available_battery_energy_wh=None,safety_guarantee=False)
