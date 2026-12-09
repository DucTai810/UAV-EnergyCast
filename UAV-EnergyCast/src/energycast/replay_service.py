"""Read-only, prefix-only telemetry replay with pinned real forecasting models."""
from __future__ import annotations
from pathlib import Path
import json
import threading
import time

import numpy as np
import pandas as pd
import torch

from .common_data import COMMON_FEATURES,canonical_common,pinned_mdFA_records
from .data import sha256
from .exp19_quantile_pipeline import EXP19UncertaintyPredictor
from .selected_baseline_inference import SourceSelectedPredictor


def json_safe(value):
    if isinstance(value,dict):return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,np.ndarray):return json_safe(value.tolist())
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,(np.bool_,bool)):return bool(value)
    if isinstance(value,(int,np.integer)):return int(value)
    return value


class ReplayService:
    def __init__(self,project,require_scientific_gates=True):
        self.project=Path(project);self.frames={};self.models={};self.source_models={};self.lock=threading.RLock()
        if require_scientific_gates:
            for relative in ['results/EXP26_energy_consistency_matched_v1/gate_report.json',
                'results/EXP24_strong_baselines_v1/gate_report.json']:
                if json.loads((self.project/relative).read_text())['technical_gate']!='pass':raise RuntimeError('Scientific gate incomplete')
        self.tables={d:pd.read_csv(self.project/f'results/EXP24_strong_baselines_v1/{d}_flight_splits.csv') for d in ('AMOVFLY','MDFA')}
        self.records={}
        for d,t in self.tables.items():
            t=t[t.split=='test'].sort_values('flight_id')
            self.records[d]={str(r['flight_id']):r for r in t[[c for c in ['flight_id','uav_id','scenario','split'] if c in t]].to_dict('records')}
        torch.set_num_threads(4)

    def catalog(self,dataset='AMOVFLY'):
        if dataset not in self.tables:raise ValueError('Unknown dataset')
        return json_safe(list(self.records[dataset].values()))

    def frame(self,dataset,flight):
        if dataset not in self.records or flight not in self.records[dataset]:raise ValueError('Unknown flight in the frozen replay cohort')
        key=(dataset,flight)
        with self.lock:
            if key not in self.frames:
                if dataset=='AMOVFLY':
                    path=self.project/f'data/processed/amovfly_1hz/{flight}.csv'
                    audit=json.loads((self.project/'results/EXP28_domain_shift_v1/verification.json').read_text())
                    expected=audit['local_frame_hashes'][str(path.relative_to(self.project))]
                    if sha256(path)!=expected:raise ValueError('Canonical replay frame changed')
                    self.frames[key]=pd.read_csv(path)
                else:
                    records,_=pinned_mdFA_records(self.project/'results/EXP09_power_only_MDFA_v1/remote_provenance.json')
                    allowed={r['flight_id'] for r in self.catalog('MDFA')}
                    for identity,r in records.items():
                        if identity in allowed:self.frames[('MDFA',identity)]=canonical_common(r['frame'])
                    del records
            return self.frames[key]

    def predictor(self,direction):
        with self.lock:
            if direction not in self.models:self.models[direction]=EXP19UncertaintyPredictor(self.project,direction)
            return self.models[direction]

    def forecast(self,dataset,flight,origin,budget=10.,reserve=.1,model='EXP19',agent_id=None):
        if not np.isfinite([origin,budget,reserve]).all() or origin<0 or budget<=0 or not 0<=reserve<1:
            raise ValueError('Invalid replay origin or simulated budget')
        if model not in ('EXP19','MovingAverage','SourceSelected'):raise ValueError('Unknown registered model')
        frame=self.frame(dataset,flight)
        direction='MDFA_to_AMOVFLY' if dataset=='AMOVFLY' else 'AMOVFLY_to_MDFA'
        # The inference service and response below receive only this observed prefix.
        observed=frame.loc[frame.time_s<=origin].copy()
        if observed.empty:raise ValueError('Origin before recording')
        if float(observed.time_s.iloc[-1])!=float(origin):raise ValueError('Origin must be a recorded one-second grid time')
        if origin>float(frame.time_s.iloc[-1]):raise ValueError('Replay completed')
        row=self.records[dataset][flight]
        p=observed.power_w.to_numpy(float)
        valid=np.isfinite(p[1:])&np.isfinite(p[:-1])&(p[1:]>=0)&(p[:-1]>=0)
        energy=float(p[1:][valid].sum()/3600.)
        elapsed=float(observed.time_s.iloc[-1]-observed.time_s.iloc[0])
        coverage=float(valid.sum()/max(1,len(p)-1)) if len(p)>1 else 1.
        complete=bool(valid.all())
        remaining=budget-energy if complete else None
        last=observed.iloc[-1]
        history=observed.tail(90)
        result=dict(source_mode='software_telemetry_replay',dataset_id=dataset,flight_id=flight,
            airframe_id=row['uav_id'],agent_id=agent_id or flight,scenario=row.get('scenario','Not recorded'),mission='Not recorded',
            origin_time_s=float(origin),replay_duration_s=float(frame.time_s.iloc[-1]),direction=direction,
            observed=dict(power_w=last.power_w,speed_mps=last.speed_mps,acceleration_mps2=last.acceleration_mps2,
                voltage_v=last.get('voltage_v'),current_a=last.get('current_a')),
            history=dict(time_s=history.time_s.to_numpy(),power_w=history.power_w.to_numpy()),
            audit=dict(covered_consumed_wh=energy,elapsed_s=elapsed,covered_duration_s=int(valid.sum()),coverage=coverage,
                full_prefix_energy_known=complete,rolling_forecasts_summed=False),
            simulated_budget=dict(initial_usable_wh=budget,reserve_fraction=reserve,reserve_wh=budget*reserve,
                available_wh=remaining,basis='SIMULATED usable energy at recording start; measured consumed energy',actual_capacity_wh=None),
            horizons_s=[1,5,10,30,60],model_id=model,status='waiting',warning=None,forecast=None,
            interval_status='Not yet evaluated' if model=='EXP19' else 'Unavailable for this checkpoint',
            safety_guarantee=False,locations='SIMULATED LOCATIONS; recordings are not a simultaneous real fleet')
        if len(observed)<30:return json_safe(result)
        window=observed.tail(30)
        values=window[list(COMMON_FEATURES)].to_numpy(np.float32)
        ages=window.time_s-window.source_time_s if 'source_time_s' in window else pd.Series(np.zeros(30))
        if not np.isfinite(values).all() or not np.allclose(np.diff(window.time_s),1.) or not np.isfinite(ages).all() or (ages< -1e-9).any() or (ages>.6+1e-9).any():
            result.update(status='insufficient_data',warning='Observed history has missing or stale telemetry');return json_safe(result)
        with self.lock:
            predictor=self.predictor(direction) if model=='EXP19' else None
            if model=='SourceSelected' and direction not in self.source_models:self.source_models[direction]=SourceSelectedPredictor(self.project,direction)
            started=time.perf_counter_ns()
            if predictor:
                prediction=predictor.predict(observed,float(origin))
                interval=next(r for r in prediction['calibrated_intervals'] if r['quantity']=='energy' and r['nominal_coverage']==.9)
                upper=float(interval['upper'][-1])
                records=predictor.point_records
                provenance=dict(point_experiment='EXP19_source_gain_validation_v1',uncertainty_experiment='EXP20_exp19_uncertainty_v1',
                    checkpoint_sha256=[r['checkpoint_sha256'] for r in records],calibration_domain='source',
                    selection='Frozen historical uncertainty-study reference; not a target-ranked winner')
            else:
                if model=='SourceSelected':
                    selected=self.source_models[direction];p,e=selected.predict_windows(values[None]);power,energy=p[0],e[0]
                    provenance=dict(point_experiment='EXP24_strong_baselines_v1',selected_family=selected.family,
                        checkpoint_sha256=[r['checkpoint_sha256'] for r in selected.records],calibration_domain=None,
                        source_selector_sha256=selected.selector_sha256,selection='Prespecified source-validation selector; no target ranking')
                else:
                    power=np.repeat(values[:,0].mean(),60);energy=power.cumsum()/3600.
                    provenance=dict(point_experiment='MovingAverage',checkpoint_sha256=[],calibration_domain=None)
                prediction=dict(power_w=power,energy_wh=energy,forecast_time_s=origin+np.arange(1,61),
                    calibrated_intervals=[])
                upper=None
            latency=(time.perf_counter_ns()-started)/1e6
        point=float(prediction['energy_wh'][-1])
        margin=remaining-budget*reserve if remaining is not None else None
        warning='Budget unavailable after missing consumed-energy observations' if margin is None else (
            'Simulated reserve already exhausted' if margin<=0 else 'Upper energy exceeds simulated margin' if upper is not None and upper>margin else
            'Point energy exceeds simulated margin' if point>margin else None)
        result.update(status='running',forecast=prediction,provenance=provenance,inference_latency_ms=latency,
            interval_status='Source-calibrated empirical intervals; transfer guarantee unavailable' if predictor else 'Unavailable for this model',
            energy_margin_wh=margin,warning=warning)
        return json_safe(result)

    def fleet(self,dataset,origin,size,budget,reserve,model):
        if size not in (5,10,20):raise ValueError('Fleet size must be5,10or20virtual agents')
        flights=self.catalog(dataset)[:size]
        started=time.perf_counter_ns();agents=[]
        for i,row in enumerate(flights):
            frame=self.frame(dataset,row['flight_id'])
            if origin>float(frame.time_s.iloc[-1]):
                agents.append(dict(agent_id=f'V-{i+1:02}',flight_id=row['flight_id'],airframe_id=row['uav_id'],status='completed',warning=None));continue
            agents.append(self.forecast(dataset,row['flight_id'],origin,budget,reserve,model,f'V-{i+1:02}'))
        known=[a.get('observed',{}).get('power_w') for a in agents]
        known=[float(v) for v in known if v is not None and np.isfinite(v)]
        result=dict(source_mode='software_telemetry_replay',dataset_id=dataset,origin_time_s=origin,virtual_agents=size,
            recorded_airframes=len({r['uav_id'] for r in flights}),agents=agents,
            measured_fleet_power_w=sum(known) if known else None,fleet_power_observed_agents=len(known),
            processing_ms=(time.perf_counter_ns()-started)/1e6,locations='SIMULATED LOCATIONS',model_id=model)
        return json_safe(result)

    def research_metrics(self):
        path=self.project/'results/analyses/EXP24_post_loso_v1/all_horizon_comparison.csv'
        frame=pd.read_csv(path)
        return json_safe(frame.to_dict('records'))
