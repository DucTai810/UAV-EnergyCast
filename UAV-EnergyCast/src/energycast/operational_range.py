"""Conditional battery-budget time/range and advisory route calculations.

No battery capacity is inferred. Future telemetry belongs only in evaluation.
"""
from __future__ import annotations
import math
import numpy as np


def reserve_energy(initial_wh, fraction=None, fixed_wh=None):
    if not math.isfinite(initial_wh) or initial_wh <= 0:
        raise ValueError('Initial usable scenario energy must be positive Wh')
    if (fraction is None) == (fixed_wh is None):
        raise ValueError('Use exactly one reserve definition')
    reserve = initial_wh * fraction if fraction is not None else fixed_wh
    if not math.isfinite(reserve) or reserve < 0 or reserve > initial_wh:
        raise ValueError('Invalid reserve energy')
    return float(reserve)


def estimate_range(energy_wh, horizon_s, remaining_wh, speed_mps,
                   reserve_wh=0., minimum_power_w=1., maximum_power_w=10000.):
    result=dict(status='INSUFFICIENT_EVIDENCE',time_s=None,distance_m=None,
                average_power_w=None,available_after_reserve_wh=None,
                extrapolation=None,energy_per_distance_wh_m=None,
                horizon_s=horizon_s,units=dict(time='s',distance='m',power='W',energy='Wh'),
                assumptions='Constant forecast-average power and observed/scenario horizontal ground speed',
                guaranteed_safe_range=False)
    if not isinstance(horizon_s,(int,float)) or not math.isfinite(horizon_s) or not 0<horizon_s<=60:
        result['reason']='Unsupported forecasting horizon';return result
    if remaining_wh is None or not math.isfinite(remaining_wh) or not math.isfinite(reserve_wh) or reserve_wh<0:
        result['reason']='Remaining Wh or reserve is unavailable';return result
    available=max(0.,remaining_wh-reserve_wh);result['available_after_reserve_wh']=available
    if energy_wh is None or not math.isfinite(energy_wh) or energy_wh<0:
        result['reason']='Invalid forecast energy';return result
    power=3600.*energy_wh/horizon_s;result['average_power_w']=power
    if not minimum_power_w<=power<=maximum_power_w:
        result['reason']='Forecast average power outside fixed engineering denominator limits';return result
    duration=3600.*available/power;result['time_s']=duration
    result['extrapolation']=duration>horizon_s
    if speed_mps is None or not math.isfinite(speed_mps) or speed_mps<0:
        result.update(status='SENSOR_DATA_UNAVAILABLE',reason='Horizontal ground speed unavailable; time only');return result
    result['distance_m']=speed_mps*duration
    if speed_mps>=.1:
        result['energy_per_distance_wh_m']=power/(3600.*speed_mps)
    result.update(status='FORECAST_EXTRAPOLATION' if duration>horizon_s else 'CONDITIONAL_ESTIMATE',
                  reason='Horizontal hover/near-zero speed' if speed_mps<.1 else 'Conditional on stated future regime')
    return result


def transformed_range_interval(lower_energy,upper_energy,horizon_s,remaining_wh,speed_mps,reserve_wh=0.):
    if lower_energy is None or upper_energy is None or not np.isfinite([lower_energy,upper_energy]).all() or lower_energy>upper_energy:
        return dict(status='INVALID_INTERVAL',reason='Missing, crossed or nonfinite bounds',time_lower_s=None,time_upper_s=None,
                    distance_lower_m=None,distance_upper_m=None,coverage_guarantee=False)
    low=estimate_range(upper_energy,horizon_s,remaining_wh,speed_mps,reserve_wh)
    high=estimate_range(lower_energy,horizon_s,remaining_wh,speed_mps,reserve_wh)
    return dict(status='SCENARIO_TRANSFORM' if low['time_s'] is not None and high['time_s'] is not None else 'INTERVAL_ABSTENTION',
        time_lower_s=low['time_s'],time_upper_s=high['time_s'],distance_lower_m=low['distance_m'],distance_upper_m=high['distance_m'],
        cautious_time_s=low['time_s'],cautious_distance_m=low['distance_m'],coverage_guarantee=False,
        calibration='Energy interval transformed under constant future power/speed; range coverage must be evaluated separately')


def budget_crossing(power_w,horizontal_speed_mps,available_wh):
    """Evaluation-only future right-rectangle integral, linear within its last bin.

    Stop at first missing/negative future power. A missing speed keeps the time
    outcome but makes travelled horizontal distance unavailable.
    """
    p=np.asarray(power_w,float);v=np.asarray(horizontal_speed_mps,float)
    if len(p)!=len(v):raise ValueError('Power/speed must share the future time grid')
    if available_wh<=0:return dict(time_s=0.,distance_m=0.,event=True,observed_s=0,already_exhausted=True)
    invalid=np.flatnonzero(~np.isfinite(p)|(p<0));stop=int(invalid[0]) if len(invalid) else len(p)
    p=p[:stop];v=v[:stop];spent=np.cumsum(p)/3600
    hit=np.flatnonzero(spent>=available_wh)
    if not len(hit):return dict(time_s=None,distance_m=None,event=False,observed_s=stop,already_exhausted=False)
    i=int(hit[0]);before=spent[i-1] if i else 0.;fraction=(available_wh-before)*3600/p[i]
    seconds=i+fraction
    distance=float(v[:i].sum()+v[i]*fraction) if np.isfinite(v[:i+1]).all() and (v[:i+1]>=0).all() else None
    return dict(time_s=float(seconds),distance_m=distance,event=True,observed_s=stop,already_exhausted=False)


def route_length(waypoints):
    points=np.asarray(waypoints,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('Route needs at least two finite local-metre XY waypoints')
    return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())


def mission_assessment(remaining_wh,reserve_wh,power_w,speed_mps,mission_waypoints,home_xy,
                       horizon_s=60,upper_power_w=None):
    result=dict(status='INSUFFICIENT_EVIDENCE',advisory_only=True,simulation=True,
                physical_flight_control=False,horizon_s=horizon_s,
                units=dict(distance='m',duration='s',energy='Wh',power='W'))
    if remaining_wh is None or speed_mps is None or power_w is None:
        result.update(status='SENSOR_DATA_UNAVAILABLE',reason='Missing energy, motion or forecast');return result
    if not np.isfinite([remaining_wh,reserve_wh,power_w,speed_mps,horizon_s]).all() or reserve_wh<0 or power_w<1 or speed_mps<.1:
        result.update(status='INSUFFICIENT_EVIDENCE',reason='Invalid energy/reserve or near-zero return speed/power');return result
    distance=route_length(mission_waypoints);points=np.asarray(mission_waypoints,float);home=np.asarray(home_xy,float)
    if home.shape!=(2,) or not np.isfinite(home).all():raise ValueError('Invalid home point')
    direct_home=float(np.linalg.norm(points[0]-home))
    after_home=float(np.linalg.norm(points[-1]-home))
    # The synthetic route explicitly includes its return leg. Real obstacles,
    # wind, altitude/landing energy and no-fly restrictions remain unmodelled.
    mission_s=distance/speed_mps;return_s=after_home/speed_mps;now_home_s=direct_home/speed_mps
    required_power=upper_power_w if upper_power_w is not None else power_w
    if not math.isfinite(required_power) or required_power<1:
        result.update(reason='Invalid upper power');return result
    mission_energy=required_power*mission_s/3600;return_energy=required_power*return_s/3600
    home_energy=required_power*now_home_s/3600
    margin=remaining_wh-mission_energy-return_energy-reserve_wh
    home_margin=remaining_wh-home_energy-reserve_wh
    status='RETURN_BUDGET_INSUFFICIENT' if home_margin<0 else 'MISSION_BUDGET_INSUFFICIENT' if margin<0 else 'MISSION_BUDGET_FEASIBLE'
    flags=[]
    if mission_s+return_s>horizon_s or now_home_s>horizon_s:flags.append('FORECAST_EXTRAPOLATION')
    if upper_power_w is not None and upper_power_w>1.5*power_w:flags.append('HIGH_FORECAST_UNCERTAINTY')
    result.update(status=status,flags=flags,reason='Synthetic piecewise-linear route; constant forecast-average power and return speed',
        remaining_wh=remaining_wh,reserve_wh=reserve_wh,mission_distance_m=distance,
        distance_home_now_m=direct_home,return_distance_after_mission_m=after_home,
        mission_duration_s=mission_s,return_duration_s=return_s,mission_energy_wh=mission_energy,
        return_energy_wh=return_energy,home_now_energy_wh=home_energy,
        return_margin_wh=home_margin,mission_margin_wh=margin,
        reserve_after_return_wh=remaining_wh-mission_energy-return_energy,
        geometry='Explicit synthetic route; direct home segment is a scenario assumption, not verified traversability',
        missing_operational_factors=['wind','obstacles','no-fly permissions','altitude/landing energy'])
    return result
