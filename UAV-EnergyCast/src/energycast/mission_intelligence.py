"""Transparent synthetic route, station and task allocation advisory engine.

Functions consume issued forecasts/current state only. Evaluation truth is kept
outside this module. No aircraft control, physical reachability or safety claim.
"""
from __future__ import annotations
import math
import numpy as np


def default_stations():
    return [dict(id='S-CENTRAL',xy_m=[570.,600.],available=True,capacity=2,queue=0,charge_s=120,supported_types=['virtual']),
            dict(id='S-EAST',xy_m=[1250.,950.],available=True,capacity=1,queue=2,charge_s=180,supported_types=['virtual']),
            dict(id='S-NORTH',xy_m=[450.,1100.],available=True,capacity=1,queue=0,charge_s=150,supported_types=['virtual'])]


def route_assessment(agent,mission,station,power=None):
    result=dict(status='UNAVAILABLE',simulation=True,advisory_only=True,units=dict(energy='Wh',distance='m',duration='s'))
    p=agent.get('power_w') if power is None else power
    required=[p,agent.get('remaining_wh'),agent.get('reserve_wh'),agent.get('speed_mps')]
    if any(x is None for x in required) or not np.isfinite(required).all() or p<1 or agent['speed_mps']<.1 or agent['reserve_wh']<0:return result
    current=np.asarray(agent['xy_m'],float);waypoints=np.asarray(mission['waypoints_xy_m'],float);home=np.asarray(station['xy_m'],float)
    if waypoints.ndim!=2 or waypoints.shape[1]!=2 or not len(waypoints) or current.shape!=(2,) or home.shape!=(2,) or not np.isfinite(np.r_[current,waypoints.ravel(),home]).all():raise ValueError('Finite local XY coordinates required')
    travel=float(np.linalg.norm(waypoints[0]-current));between=float(np.linalg.norm(np.diff(waypoints,axis=0),axis=1).sum());back=float(np.linalg.norm(home-waypoints[-1]))
    service=float(mission.get('service_s',0));hover=float(mission.get('hover_s',0))
    if service<0 or hover<0:raise ValueError('Negative service duration')
    speed=agent['speed_mps'];travel_s=(travel+between)/speed;return_s=back/speed;total=travel_s+return_s+service+hover
    energy=p*total/3600;reserve=agent['reserve_wh'];margin=agent['remaining_wh']-energy-reserve
    deadline=mission.get('deadline_s',float('inf'));arrival=mission.get('arrival_s',0)
    result.update(status='FEASIBLE' if margin>=0 and arrival+total<=deadline else 'INSUFFICIENT_BUDGET' if margin<0 else 'DEADLINE_INFEASIBLE',
        travel_distance_m=travel+between,return_distance_m=back,total_distance_m=travel+between+back,
        response_s=travel/speed,travel_s=travel_s,service_s=service,hover_s=hover,return_s=return_s,total_duration_s=total,
        travel_energy_wh=p*travel_s/3600,mission_energy_wh=p*(service+hover)/3600,return_energy_wh=p*return_s/3600,
        required_energy_wh=energy,reserve_wh=reserve,required_with_reserve_wh=energy+reserve,margin_wh=margin,
        reserve_after_arrival_wh=agent['remaining_wh']-energy,extrapolated=total>60,station_id=station['id'],
        assumptions='Synthetic piecewise-linear geometry; constant issued average power/speed; no obstacles, wind, altitude, payload response or physical certification')
    return result


def rank_candidates(agents,mission,stations,policy='EXP19Point',seed=0,now_s=0):
    candidates=[]
    for agent in agents:
        if not agent.get('available',True) or agent.get('busy_until_s',0)>now_s:continue
        if agent.get('remaining_wh') is None or agent.get('power_w') is None:continue
        routes=[]
        for station in stations:
            if not station['available'] or agent.get('uav_type','virtual') not in station.get('supported_types',['virtual']):continue
            if mission.get('return_station_id') and mission['return_station_id']!=station['id']:continue
            route=route_assessment(agent,mission,station)
            if route['status']!='UNAVAILABLE':routes.append(route)
        if not routes:continue
        feasible=[r for r in routes if r['status']=='FEASIBLE']
        if policy not in ['Random','Nearest','HighestBattery'] and not feasible:continue
        selected=min(feasible or routes,key=lambda r:(r['total_duration_s'],r['required_energy_wh'],r['station_id']))
        score=selected['response_s']+0.1*selected['total_duration_s']
        if policy=='Nearest':score=selected['travel_distance_m']
        if policy=='HighestBattery':score=-agent['remaining_wh']
        if policy=='Random':score=float(np.random.default_rng(seed+sum(ord(x) for x in agent['id'])).random())
        candidates.append(dict(agent_id=agent['id'],flight_id=agent.get('flight_id'),score=score,**selected,
            reason='Energy/reserve/deadline gate then response-time ranking' if policy not in ['Random','Nearest','HighestBattery'] else 'Geometry/battery/random control; budget may fail',
            remaining_wh=agent['remaining_wh'],ground_speed_mps=agent['speed_mps'],model_id=policy))
    candidates.sort(key=lambda x:(x['score'],x['agent_id']))
    for i,c in enumerate(candidates):c['rank']=i+1
    return dict(status='CANDIDATES_AVAILABLE' if candidates else 'NO_FEASIBLE_CANDIDATE',ranked=candidates,
        recommendation=candidates[0] if candidates else None,origin_s=now_s,simulation=True,advisory_only=True,
        units=dict(energy='Wh',distance='m',duration='s'),uncertainty_status='Issued energy upper bound' if policy=='EXP19Upper90' else 'Point forecast/scenario; no calibrated range guarantee')


def station_recommendation(agent,stations,policy='AvailabilityAware',upper_power=None):
    rows=[]
    for s in stations:
        if agent.get('uav_type','virtual') not in s.get('supported_types',['virtual']):continue
        d=float(np.linalg.norm(np.asarray(agent['xy_m'])-s['xy_m']))
        p=upper_power if policy=='Upper90' else agent.get('power_w')
        if p is None or not math.isfinite(p) or p<1 or agent.get('speed_mps',0)<.1 or agent.get('remaining_wh') is None:continue
        duration=d/agent['speed_mps'];energy=p*duration/3600
        wait=math.ceil(s['queue']/max(1,s['capacity']))*s['charge_s'];margin=agent['remaining_wh']-energy-agent['reserve_wh']
        eligible=bool(s['available'] and margin>=0)
        score=d if policy=='NearestStation' else energy if policy=='LowestEnergy' else duration if policy=='MinimumTime' else duration+wait
        rows.append(dict(station_id=s['id'],distance_m=d,duration_s=duration,energy_wh=energy,reserve_margin_wh=margin,
            waiting_s=wait,available=s['available'],eligible=eligible,score=score,capacity=s['capacity'],queue=s['queue']))
    feasible=[r for r in rows if r['eligible']]
    # Nearest/energy/time controls choose without queue awareness, but never
    # knowingly recommend a closed station or a negative advisory reserve.
    recommendation=min(feasible,key=lambda x:(x['score'],x['station_id'])) if feasible else None
    return dict(status='RECOMMENDED' if recommendation else 'NO_FEASIBLE_STATION',candidates=rows,recommendation=recommendation,
        policy=policy,simulation=True,advisory_only=True,units=dict(distance='m',energy='Wh',duration='s'))


def reassign(current_id,ranking,reason,now_s,last_switch_s=-float('inf'),policy='Hysteresis',current_margin_wh=None):
    proposal=ranking.get('recommendation');trigger=reason in ['ENERGY_MARGIN','RANGE_DECREASE','UNCERTAINTY','UNAVAILABLE','PRIORITY','STATION_CLOSED']
    if policy=='NoReassignment' or not trigger or not proposal or proposal['agent_id']==current_id:return dict(status='NO_SWITCH',reason=reason,simulation=True)
    forced=reason in ['UNAVAILABLE','STATION_CLOSED']
    gain=proposal['margin_wh']-(current_margin_wh if current_margin_wh is not None else -float('inf'))
    if policy=='Hysteresis' and not forced and (now_s-last_switch_s<30 or gain<.2):return dict(status='HYSTERESIS_HOLD',reason=reason,margin_gain_wh=gain,simulation=True)
    return dict(status='ADVISORY_REASSIGNMENT',from_agent=current_id,to_agent=proposal['agent_id'],reason=reason,
        handoff_delay_s=10,additional_handoff_energy_wh=None,energy_cost_status='Not identified by route-independent electrical traces',
        mission=proposal,simulation=True,advisory_only=True)


def agents_from_frame(frame):
    result=[]
    for a in frame['agents']:
        forecast=a.get('forecast');budget=a.get('simulated_budget') or {};motion=a.get('motion') or {};mission=a.get('synthetic_mission') or {}
        energy=forecast['energy_wh'][59] if forecast else None
        result.append(dict(id=a['agent_id'],flight_id=a['flight_id'],xy_m=mission.get('current_xy_m',[0,0]),
            remaining_wh=budget.get('available_wh'),reserve_wh=budget.get('reserve_wh',0),speed_mps=motion.get('range_speed_mps'),
            power_w=60*energy if energy is not None else None,available=a.get('status')!='completed' and bool(forecast),busy_until_s=0,uav_type='virtual'))
    return result
