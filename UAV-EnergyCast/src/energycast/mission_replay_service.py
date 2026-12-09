"""Version2 composition around the frozen EXP17 forecasting service."""
from pathlib import Path
import json,time,math
import numpy as np
import pandas as pd
from .replay_service import ReplayService,json_safe
from .data import sha256,cumulative_energy
from .exp19_quantile_pipeline import selected_members
from .operational_range import reserve_energy,estimate_range,transformed_range_interval,mission_assessment,route_length


class MissionReplayService:
    def __init__(self,project):
        self.project=Path(project);self.legacy=ReplayService(project);self.motion={};self.points={};self.comparison_cache=None
        self.manifest={r['flight_id']:r for r in json.loads((self.project/'results/EXP33_data_feasibility_v1/dataset_manifest.json').read_text())}
        self.scenarios=json.loads((self.project/'configs/mission_scenarios_v1.json').read_text())['scenarios']
        for n in [34,35,36]:
            name={34:'EXP34_remaining_range_v1',35:'EXP35_range_uncertainty_v1',36:'EXP36_mission_support_v1'}[n]
            if json.loads((self.project/f'results/{name}/verification.json').read_text())['technical_gate']!='pass':raise RuntimeError('Range/mission gate incomplete')

    def derived(self,dataset,flight):
        if flight not in self.legacy.records.get(dataset,{}):raise ValueError('Unknown held-out recording')
        if flight not in self.motion:
            record=self.manifest[flight];path=self.project/record['path']
            if sha256(path)!=record['sha256']:raise ValueError('Derived telemetry changed')
            with np.load(path) as z:self.motion[flight]={k:z[k] for k in z.files}
        f=self.motion[flight]
        if dataset=='MDFA' and (dataset,flight) not in self.legacy.frames:
            frame=pd.DataFrame(dict(time_s=f['time_s'],source_time_s=f['source_time_s'],power_w=f['power_w'],speed_mps=f['speed3d_mps'],
                acceleration_mps2=np.sqrt(f['accel_x']**2+f['accel_y']**2+f['accel_z']**2)))
            invalid=~np.isfinite(frame.power_w)|(frame.power_w<0)
            frame.loc[invalid,['power_w','speed_mps','acceleration_mps2']]=np.nan
            self.legacy.frames[(dataset,flight)]=frame
        return f

    def state(self,dataset,flight,origin,budget=10.,reserve=.1,model='EXP19',horizon=60,
              scenario='bridge',reserve_mode='fraction',speed_override=None,remaining_override=None,agent_id=None):
        if horizon not in [1,5,10,30,60]:raise ValueError('Use a validated1/5/10/30/60s conditioning horizon')
        reserved=reserve_energy(budget,fraction=reserve) if reserve_mode=='fraction' else reserve_energy(budget,fixed_wh=reserve) if reserve_mode=='fixed' else None
        if reserved is None:raise ValueError('Unknown reserve mode')
        if speed_override is not None and (not np.isfinite(speed_override) or speed_override<0 or speed_override>100):raise ValueError('Invalid scenario horizontal speed')
        if remaining_override is not None and (not np.isfinite(remaining_override) or remaining_override<0):raise ValueError('Invalid scenario remaining Wh')
        if model not in ['EXP19','EXP19Point','SourceSelected','MovingAverage','Persistence']:raise ValueError('Unknown model')
        start=time.perf_counter();motion=self.derived(dataset,flight);load_ms=(time.perf_counter()-start)*1000
        duration=float(motion['time_s'][-1])
        if origin>duration:return dict(agent_id=agent_id or flight,flight_id=flight,status='completed',replay_duration_s=duration,
            warning=None,mission_support=dict(status='EVALUATION_COMPLETED'),remaining_range=None)
        base_model=model if model in ['EXP19','SourceSelected','MovingAverage'] else 'MovingAverage'
        start=time.perf_counter();a=self.legacy.forecast(dataset,flight,origin,budget,reserved/budget,base_model,agent_id)
        forecast_ms=(time.perf_counter()-start)*1000
        if model in ['Persistence','EXP19Point'] and a['forecast']:
            raw=self.legacy.frame(dataset,flight).loc[lambda f:f.time_s<=origin].tail(30)[['power_w','speed_mps','acceleration_mps2']].to_numpy(np.float32)
            if model=='EXP19Point' and a['direction'] not in self.points:
                self.points[a['direction']]=selected_members(self.project,a['direction'])
            start=time.perf_counter()
            if model=='Persistence':p=np.repeat(raw[-1,0],60);e=cumulative_energy(p)
            else:
                predictor,records=self.points[a['direction']];pp,ee=predictor.predict_windows(raw[None]);p,e=pp[0],ee[0]
            a['inference_latency_ms']=(time.perf_counter()-start)*1000
            a['forecast']=dict(power_w=p.tolist(),energy_wh=e.tolist(),forecast_time_s=(origin+np.arange(1,61)).tolist(),calibrated_intervals=[])
            a['interval_status']='Not available for point-only mode'
            a['provenance']=dict(point_experiment='EXP19_source_gain_validation_v1' if model=='EXP19Point' else 'Persistence',
                checkpoint_sha256=[r['checkpoint_sha256'] for r in records] if model=='EXP19Point' else [],calibration_domain=None)
            forecast_ms+=a['inference_latency_ms']
        a['model_id']=model;ix=int(origin)
        if ix!=origin:raise ValueError('Replay origin must be an integer grid second')
        speed=float(motion['horizontal_speed_mps'][ix]);gs=speed_override if speed_override is not None else speed
        a['motion']=dict(horizontal_ground_speed_mps=speed,range_speed_mps=gs,speed_basis='SIMULATED override' if speed_override is not None else 'Observed horizontal velocity norm',
            speed3d_mps=float(motion['speed3d_mps'][ix]),vertical_speed_mps=float(motion['vz_mps'][ix]),
            latitude_deg=float(motion['latitude_deg'][ix]),longitude_deg=float(motion['longitude_deg'][ix]),
            frame_documentation='AMOVFLY documented ground frame' if dataset=='AMOVFLY' else 'MDFA coordinate frame unverified')
        start=time.perf_counter();prefix=motion['power_w'][:ix+1];complete=bool(np.isfinite(prefix).all() and (prefix>=0).all())
        remaining=budget-float(prefix[1:].sum()/3600) if complete else None
        if remaining_override is not None:remaining=remaining_override
        integration_ms=(time.perf_counter()-start)*1000
        a['simulated_budget'].update(available_wh=remaining,reserve_wh=reserved,reserve_mode=reserve_mode,
            remaining_basis='SIMULATED remaining-Wh override' if remaining_override is not None else 'Simulated initial Wh minus measured complete-prefix consumption')
        index=int((agent_id or 'V-01').split('-')[-1]) if (agent_id or 'V-01').split('-')[-1].isdigit() else 1
        xy=np.array([840+index*32+180*math.sin(origin/100+index*.5),660+index*20+140*math.cos(origin/130+index)])
        home=np.array([570.,600.]);definition=next((s for s in self.scenarios if s['id']==scenario),None)
        if definition is None:raise ValueError('Unknown synthetic mission scenario')
        pattern=np.array(definition['waypoints'],float);scale=definition['nominal_roundtrip_s']*5/(route_length(pattern)+np.linalg.norm(pattern[-1]-np.array([-.15,0.])))
        waypoints=pattern*scale+xy
        a['synthetic_mission']=dict(id=scenario,name=definition['name'],current_xy_m=xy.tolist(),waypoints_xy_m=waypoints.tolist(),home_xy_m=home.tolist(),
            alternative_stations_xy_m=[[1250,950],[450,1100]],locations_simulated=True,waypoints_simulated=True,obstacles_not_modelled=True)
        start=time.perf_counter();estimates=[]
        energy_interval=next((q for q in (a.get('forecast') or {}).get('calibrated_intervals',[]) if q['quantity']=='energy' and q['nominal_coverage']==.9),None)
        for j,h in enumerate([1,5,10,30,60]):
            energy=a['forecast']['energy_wh'][h-1] if a.get('forecast') else None
            point=estimate_range(energy,h,remaining,gs,reserved)
            bounds=transformed_range_interval(energy_interval['lower'][j],energy_interval['upper'][j],h,remaining,gs,reserved) if energy_interval else None
            estimates.append(dict(horizon_s=h,point=point,scenario_interval=bounds))
        chosen=next(r for r in estimates if r['horizon_s']==horizon)
        a['remaining_range']=dict(active_horizon_s=horizon,**chosen,all_horizons=estimates,
            battery_calibrated=False,range_coverage_guarantee=False,range_interval_basis='Inverse source-energy interval; no inherited range guarantee',
            future_regime='Constant forecast-average power and observed/scenario horizontal ground speed')
        range_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter();upper=energy_interval['upper'][[1,5,10,30,60].index(horizon)]*3600/horizon if energy_interval else None
        pavg=chosen['point']['average_power_w']
        a['mission_support']=mission_assessment(remaining,reserved,pavg,gs,waypoints,home,horizon,upper_power_w=upper)
        a['mission_point']=mission_assessment(remaining,reserved,pavg,gs,waypoints,home,horizon)
        decision_ms=(time.perf_counter()-start)*1000
        margin=remaining-reserved if remaining is not None else None
        future=a.get('forecast');last_energy=future['energy_wh'][-1] if future else None
        upper60=energy_interval['upper'][-1] if energy_interval else None
        a['energy_margin_wh']=margin
        a['warning']='Budget unavailable after missing prefix power' if margin is None else 'Simulated reserve already exhausted' if margin<=0 else 'Upper energy exceeds simulated margin' if upper60 is not None and upper60>margin else 'Point energy exceeds simulated margin' if last_energy is not None and last_energy>margin else None
        a['stage_latency_ms']=dict(derived_motion_load=load_ms,forecast_service=forecast_ms,
            model_inference=a.get('inference_latency_ms'),energy_integration=integration_ms,range_estimation=range_ms,mission_decision=decision_ms)
        a['classifications']=dict(power='measured',voltage_current='measured_if_available',horizontal_speed='measured_component_norm',
            usable_battery_wh='simulated_uncalibrated',mission_and_positions='simulated',range='conditional_estimate_or_extrapolation',
            uncertainty='source_calibrated_energy_interval_transformed_without_range_guarantee' if energy_interval else 'not_available')
        return json_safe(a)

    def fleet(self,dataset='AMOVFLY',origin=0,size=5,budget=10.,reserve=.1,model='EXP19',horizon=60,scenario='bridge',
              reserve_mode='fraction',speed_override=None,remaining_override=None,flight_id=None):
        if size not in [1,5,10,20]:raise ValueError('Fleet size must be1/5/10/20')
        flights=self.legacy.catalog(dataset)
        if flight_id is not None:
            if flight_id not in {r['flight_id'] for r in flights}:raise ValueError('Unknown flight selection')
            flights=sorted(flights,key=lambda r:r['flight_id']!=flight_id)
        flights=flights[:size];started=time.perf_counter()
        agents=[self.state(dataset,row['flight_id'],origin,budget,reserve,model,horizon,scenario,reserve_mode,speed_override,remaining_override,f'V-{i+1:02}') for i,row in enumerate(flights)]
        elapsed=(time.perf_counter()-started)*1000
        available=[a.get('simulated_budget',{}).get('available_wh') for a in agents];known=[max(0,x) for x in available if x is not None]
        power=[a.get('observed',{}).get('power_w') for a in agents];power=[p for p in power if p is not None and np.isfinite(p)]
        statuses=[a.get('mission_support',{}).get('status','INSUFFICIENT_EVIDENCE') for a in agents]
        result=dict(source_mode='software_telemetry_replay',application_version='Smart City v2 / EXP39',dataset_id=dataset,origin_time_s=origin,
            virtual_agents=size,agents=agents,model_id=model,processing_ms=elapsed,
            recorded_airframes=len({r['uav_id'] for r in flights}),measured_fleet_power_w=sum(power) if power else None,
            fleet_power_observed_agents=len(power),known_scenario_remaining_wh=sum(known) if known else None,remaining_energy_known_agents=len(known),
            advisory_alerts=sum(s in ['RETURN_BUDGET_INSUFFICIENT','MISSION_BUDGET_INSUFFICIENT'] for s in statuses),
            data_unavailable_agents=sum(a.get('forecast') is None for a in agents),deadline_missed=elapsed>1000,
            locations='LOCAL SYNTHETIC CITY; not the collection site',jetson_measured=False)
        serial=time.perf_counter();json.dumps(json_safe(result),allow_nan=False)
        result['serialization_ms']=(time.perf_counter()-serial)*1000
        result['processing_ms']=(time.perf_counter()-started)*1000
        result['deadline_missed']=result['processing_ms']>1000
        return json_safe(result)

    def comparisons(self):
        if self.comparison_cache is None:
            f=pd.read_csv(self.project/'results/EXP34_remaining_range_v1/flight_range_metrics.csv')
            f=f[(f.budget_wh==10)&np.isclose(f.reserve_fraction,.1)]
            columns=['time_mae_s','time_rmse_s','distance_mae_m','distance_rmse_m','distance_overestimation_rate','censoring_rate','denominator_abstention_rate']
            ranges=f.groupby(['direction','split','model','horizon_s','protocol_group'])[columns].mean().reset_index()
            self.comparison_cache=dict(forecasting=self.legacy.research_metrics(),range=ranges.to_dict('records'),
                range_protocol='EXP34 simulated10Wh/10%reserve; per-model available-origin descriptive errors. Paired claims require matched-origin supplement.',
                reference='results/EXP34_remaining_range_v1/paired_matched_origin_bootstrap_v1.csv',
                unsupported_metrics='Not measured for a model unless shown; historical and matched groups remain separate')
        return json_safe(self.comparison_cache)
