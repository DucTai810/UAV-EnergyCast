"""Flight-cluster summaries and paired inference for correlated budget scenarios."""
import numpy as np
import pandas as pd


def ratio(n,d): return float(n/d) if d else np.nan


def summarize_events(events):
    columns=["tp","fp","fn","tn","labelled_origins","censored_origins","true_events","detected_events","missed_events",
             "false_alert_events","redundant_alert_clusters","censored_alert_clusters","event_before_model_ready"]
    output=[]
    for keys,part in events.groupby(["direction","reserve_fraction","policy"],sort=True):
        row=dict(zip(("direction","reserve_fraction","policy"),keys)); row.update({k:int(part[k].sum()) for k in columns})
        row.update(n_flights=part.flight_id.nunique(),n_episode_budget_pairs=len(part),
            event_precision=ratio(row["detected_events"],row["detected_events"]+row["false_alert_events"]),
            event_recall=ratio(row["detected_events"],row["true_events"]),
            all_observed_crossing_recall=ratio(row["detected_events"],row["true_events"]+row["event_before_model_ready"]),
            unwarned_observed_crossings=row["missed_events"]+row["event_before_model_ready"],
            window_precision=ratio(row["tp"],row["tp"]+row["fp"]),window_recall=ratio(row["tp"],row["tp"]+row["fn"]),
            window_false_positive_rate=ratio(row["fp"],row["fp"]+row["tn"]),
            false_alert_clusters_per_flight=row["false_alert_events"]/part.flight_id.nunique(),
            mean_correct_lead_s=float(part.correct_warning_lead_time_s.mean()),median_correct_lead_s=float(part.correct_warning_lead_time_s.median()))
        output.append(row)
    return pd.DataFrame(output)


def paired_flight_bootstrap(events,policy,reference,replicates=2000,seed=71):
    keys=["flight_id","simulated_initial_budget_wh"]
    a=events[events.policy==policy].set_index(keys); b=events[events.policy==reference].set_index(keys)
    if set(a.index)!=set(b.index): raise ValueError("Policies must share every flight-budget scenario")
    b=b.loc[a.index]; columns=["true_events","detected_events","false_alert_events","tp","fp","tn"]
    left=a.groupby(level="flight_id")[columns].sum(); right=b.groupby(level="flight_id")[columns].sum().loc[left.index]
    rng=np.random.default_rng(seed); locations=rng.integers(0,len(left),(replicates,len(left)))
    rows=[]
    for name in ("event_recall","event_precision","false_alert_clusters_per_flight","window_false_positive_rate"):
        def calculate(frame,index):
            values={c:frame[c].to_numpy()[index].sum(axis=-1) for c in columns}
            if name=="false_alert_clusters_per_flight": return values["false_alert_events"]/index.shape[-1]
            if name=="event_recall": num,den=values["detected_events"],values["true_events"]
            elif name=="event_precision": num,den=values["detected_events"],values["detected_events"]+values["false_alert_events"]
            else: num,den=values["fp"],values["fp"]+values["tn"]
            return np.divide(num,den,out=np.full_like(np.asarray(num,dtype=float),np.nan),where=den!=0)
        values=calculate(left,locations)-calculate(right,locations)
        observed=float(calculate(left,np.arange(len(left)))-calculate(right,np.arange(len(right))))
        valid=values[np.isfinite(values)]
        rows.append(dict(policy=policy,reference=reference,metric=name,n_flights=len(left),n_correlated_scenarios=len(a),
            delta=observed,ci95_low=float(np.quantile(valid,.025)) if len(valid) else np.nan,
            ci95_high=float(np.quantile(valid,.975)) if len(valid) else np.nan,valid_bootstrap_replicates=len(valid)))
    common=(a.detected_events==1)&(b.detected_events==1)
    difference=(a.loc[common,"correct_warning_lead_time_s"]-b.loc[common,"correct_warning_lead_time_s"]).groupby(level="flight_id").mean()
    if len(difference):
        values=difference.to_numpy(); loc=rng.integers(0,len(values),(replicates,len(values))); draws=values[loc].mean(axis=1)
        rows.append(dict(policy=policy,reference=reference,metric="paired_common_event_lead_seconds",n_flights=len(values),
            n_correlated_scenarios=int(common.sum()),delta=float(values.mean()),ci95_low=float(np.quantile(draws,.025)),
            ci95_high=float(np.quantile(draws,.975)),valid_bootstrap_replicates=replicates))
    return rows
