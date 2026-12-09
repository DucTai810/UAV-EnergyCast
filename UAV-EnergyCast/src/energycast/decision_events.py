"""Observed budget-crossing events with explicit replay censoring rules."""
import numpy as np

from .common_data import COMMON_FEATURES


def first_power_episode(frame,minimum_rows=30):
    if len(frame)>1 and not np.allclose(np.diff(frame.time_s),1.):
        raise ValueError("Episode requires consecutive 1 Hz timestamps")
    good=np.isfinite(frame.power_w)&(frame.power_w>=0)
    start=None
    for index,value in enumerate(np.r_[good.to_numpy(),False]):
        if value and start is None: start=index
        if not value and start is not None:
            if index-start>=minimum_rows: return frame.iloc[start:index].reset_index(drop=True)
            start=None
    return None


def history_only_origins(episode,lookback=30,stride=5):
    values=episode[list(COMMON_FEATURES)].to_numpy(np.float32)
    indices=np.arange(lookback-1,len(episode),stride)
    bad=np.r_[0,np.cumsum(~np.isfinite(values).all(axis=1))]
    indices=indices[(bad[indices+1]-bad[indices-lookback+1])==0]
    x=np.stack([values[i-lookback+1:i+1] for i in indices]) if len(indices) else np.empty((0,lookback,3),np.float32)
    return indices,x


def assess_budget_event(episode,indices,warnings,budget_wh,reserve_fraction,horizon=60,stride=5):
    """One simulated consumed-energy crossing per episode/budget.

    Early false windows remain false even when a long warning cluster eventually
    detects a true event. Lead time uses the earliest CORRECT warning within the
    stated horizon, not an arbitrarily early false warning. Duplicate matched
    clusters count separately as redundant alerts and as false event alerts.
    """
    if len(indices)!=len(warnings) or budget_wh<=0 or not 0<=reserve_fraction<1:
        raise ValueError("Invalid event evaluation inputs")
    power=episode.power_w.to_numpy(float)
    if not np.isfinite(power).all() or (power<0).any(): raise ValueError("Missing energy cannot be bridged")
    spent=np.r_[0.,np.cumsum(power[1:])/3600]
    effective=budget_wh*(1-reserve_fraction)
    crossings=np.flatnonzero(spent>effective)
    crossing=int(crossings[0]) if len(crossings) else None
    early=crossing is not None and (not len(indices) or crossing<=indices[0])
    keep=np.ones(len(indices),bool) if crossing is None else indices<crossing
    indices=np.asarray(indices)[keep]; warning=np.asarray(warnings,dtype=bool)[keep]
    positive=np.zeros(len(indices),bool) if crossing is None else crossing<=indices+horizon
    negative=(indices+horizon<=len(episode)-1)&~positive
    labelled=positive|negative
    tp=int((warning&positive).sum()); fp=int((warning&negative).sum())
    fn=int((~warning&positive).sum()); tn=int((~warning&negative).sum())
    alert_locations=np.flatnonzero(warning)
    clusters=[]
    for location in alert_locations:
        if not clusters or indices[location]-indices[clusters[-1][-1]]>stride:
            clusters.append([location])
        else: clusters[-1].append(location)
    matched=[cluster for cluster in clusters if positive[cluster].any()]
    true_event=int(crossing is not None and not early)
    detected=int(bool(matched) and bool(true_event))
    false_clusters=sum(not positive[cluster].any() and negative[cluster].any() for cluster in clusters)
    redundant=max(0,len(matched)-1)
    censored_clusters=sum(not labelled[cluster].any() for cluster in clusters)
    correct=np.flatnonzero(warning&positive)
    lead=float(crossing-indices[correct[0]]) if detected and len(correct) else np.nan
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,labelled_origins=int(labelled.sum()),censored_origins=int((~labelled).sum()),
                true_events=true_event,detected_events=detected,missed_events=true_event-detected,
                false_alert_events=int(false_clusters+redundant),redundant_alert_clusters=redundant,censored_alert_clusters=int(censored_clusters),
                event_before_model_ready=int(early),correct_warning_lead_time_s=lead,
                crossing_elapsed_s=float(episode.time_s.iloc[crossing]-episode.time_s.iloc[0]) if crossing is not None else np.nan,
                crossing_flight_time_s=float(episode.time_s.iloc[crossing]) if crossing is not None else np.nan,
                episode_start_s=float(episode.time_s.iloc[0]),episode_end_s=float(episode.time_s.iloc[-1]),
                simulated_initial_budget_wh=budget_wh,simulated_reserve_wh=budget_wh*reserve_fraction)
