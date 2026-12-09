"""Observed-prefix inference for the three-seed common-feature quantile ensemble."""
from pathlib import Path

import numpy as np
import torch

from .common_data import COMMON_FEATURES
from .data import sha256
from .models import EnergyCast
from .probabilistic import FrozenQuantiles,expand_intervals


class CommonReliableEnsemble:
    def __init__(self,project:Path,experiment_id:str,direction:str,calibration:list):
        self.project=Path(project)
        self.experiment_id,self.direction=experiment_id,direction
        self.points,self.heads=[],[]
        self.calibration=calibration
        folder=self.project/"checkpoints"/experiment_id/direction
        reference=None
        for seed in (42,43,44):
            point_path=folder/f"TCN_E_seed{seed}.pt"
            head_path=folder/f"Quantiles_seed{seed}.pt"
            record=torch.load(point_path,map_location="cpu",weights_only=True)
            qrecord=torch.load(head_path,map_location="cpu",weights_only=True)
            if record["features"]!=list(COMMON_FEATURES) or record["direction"]!=direction or record["config"]["sample_interval_s"]!=1.:
                raise ValueError("Checkpoint feature, direction or sampling contract mismatch")
            if qrecord["point_sha256"]!=sha256(point_path):
                raise ValueError("Quantile head does not match this frozen point checkpoint")
            if record["config"]["training_seeds"]!=[42,43,44]:
                raise ValueError("Unsupported ensemble seed configuration")
            cfg=record["config"]
            signature=(record["scaler_mean"],record["scaler_scale"],record["power_scale_w"],record["energy_scales_wh"])
            if reference is not None and signature!=reference:
                raise ValueError("Ensemble checkpoints use inconsistent source normalization")
            reference=signature
            point=EnergyCast(features=3,variant="E",channels=cfg["channels"],dilations=cfg["dilations"],kernel=cfg["kernel_size"],dropout=cfg["dropout"])
            point.load_state_dict(record["state_dict"]); point.eval()
            head=FrozenQuantiles(channels=cfg["channels"],horizons=cfg["horizons_s"],levels=cfg["quantiles"])
            head.load_state_dict(qrecord["state_dict"]); head.eval()
            self.points.append(point); self.heads.append(head)
        self.config=cfg
        self.mean,self.scale=np.array(reference[0]),np.array(reference[1])
        self.pscale=reference[2]
        self.escale=torch.tensor(reference[3],dtype=torch.float32)

    def predict(self,frame,origin_s,calibration_mode="one_anchor_per_flight"):
        if calibration_mode not in self.config["calibration_modes"]:
            raise ValueError("Unknown calibration target")
        # Slice explicitly even when a caller holds the complete replay record.
        observed=frame.loc[frame.time_s<=origin_s]
        length=self.config["lookback_s"]
        if len(observed)<length:
            raise ValueError("Waiting for sufficient history")
        observed=observed.iloc[-length:]
        if float(observed.time_s.iloc[-1])!=float(origin_s) or not np.allclose(np.diff(observed.time_s),1.):
            raise ValueError("Consecutive one-second observations ending at the origin are required")
        if "source_time_s" in observed and (observed.source_time_s>observed.time_s).any():
            raise ValueError("Future source timestamp in observed history")
        values=observed[list(COMMON_FEATURES)].to_numpy(np.float32)
        if not np.isfinite(values).all() or (values[:,0]<0).any():
            raise ValueError("Insufficient data: missing/stale/invalid observed history")
        # Match float32 StandardScaler's two in-place arithmetic steps.
        scaled=(values-self.mean).astype(np.float32)
        scaled=(scaled/self.scale).astype(np.float32)
        xb=torch.tensor(scaled)[None]
        last=torch.tensor([values[-1,0]],dtype=torch.float32)
        p_total=e_total=pq_total=eq_total=None
        with torch.inference_mode():
            for point,head in zip(self.points,self.heads):
                p,e=point(xb,last,self.pscale)
                z=point.encoder(xb.transpose(1,2))[:,:,-1]
                pq,eq=head(z,p,e,self.pscale,self.escale)
                p_total=p/3 if p_total is None else p_total+p/3
                e_total=e/3 if e_total is None else e_total+e/3
                pq_total=pq/3 if pq_total is None else pq_total+pq/3
                eq_total=eq/3 if eq_total is None else eq_total+eq/3
        p,e,pq,eq=[value[0].numpy() for value in (p_total,e_total,pq_total,eq_total)]
        hidx=np.array(self.config["horizons_s"])-1
        intervals=[]
        for nominal in self.config["nominal_coverage"]:
            loidx,hiidx=(1,3) if nominal==.8 else (0,4)
            for kind,quantiles in (("power",pq[hidx]),("energy",eq)):
                matches=[row for row in self.calibration if row["target"]==kind and row["method"]=="CQR" and row["nominal_coverage"]==nominal and row["mode"]==calibration_mode]
                if len(matches)!=1:
                    raise ValueError("Missing or ambiguous source calibration record")
                lo,hi=expand_intervals(quantiles[:,loidx],quantiles[:,hiidx],np.array(matches[0]["correction"]))
                intervals.append(dict(target=kind,unit="W" if kind=="power" else "Wh",nominal_coverage=nominal,
                                      horizons_s=self.config["horizons_s"],lower=lo.tolist(),upper=hi.tolist(),
                                      calibration_mode=calibration_mode,calibration_source="source flights only; empirical coverage, no safety guarantee"))
        return dict(experiment_id=self.experiment_id,direction=self.direction,source_mode="software_telemetry_replay",
                    origin_s=float(origin_s),forecast_time_s=(float(origin_s)+np.arange(1,61)).tolist(),
                    power_w=p.tolist(),energy_wh=e.tolist(),power_quantiles_w=pq.tolist(),energy_quantiles_wh=eq.tolist(),
                    quantile_levels=self.config["quantiles"],energy_quantile_horizons_s=self.config["horizons_s"],
                    calibrated_intervals=intervals,quantile_ensemble="mean quantile functions, not mixture quantiles",
                    available_battery_energy_wh=None,real_flight_deployment=False)
