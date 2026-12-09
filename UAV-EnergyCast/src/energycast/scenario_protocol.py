"""Flight-level LOSO splits; explicitly expose scenario/airframe confounding."""
import numpy as np

from .data import validate_split


def loso_split(table,held_scenario,seed=42):
    required={"flight_id","sha256","uav_id","scenario"}
    if not required.issubset(table): raise ValueError("Flight/UAV/scenario/hash metadata required")
    if table.flight_id.duplicated().any() or table.sha256.duplicated().any(): raise ValueError("Deduplicate flights before LOSO splitting")
    if held_scenario not in set(table.scenario): raise ValueError("Unknown held-out scenario")
    result=table.copy(); result["split"]="train"
    result.loc[result.scenario==held_scenario,"split"]="test"
    rng=np.random.default_rng(seed)
    for _,group in result[result.split!="test"].groupby("uav_id",sort=True):
        locations=rng.permutation(group.index.to_numpy()); n=len(locations)
        if n<4: continue
        nv,nc=max(1,round(.15*n)),max(1,round(.1*n))
        result.loc[locations[:nv],"split"]="validation"
        result.loc[locations[nv:nv+nc],"split"]="calibration"
    validate_split(result)
    if not (result.loc[result.split=="test","scenario"]==held_scenario).all(): raise ValueError("Incorrect scenario holdout")
    if (result.loc[result.split!="test","scenario"]==held_scenario).any(): raise ValueError("Held scenario leaked into source")
    if not {"train","validation","calibration","test"}.issubset(set(result.split)): raise ValueError("Insufficient independent source flights")
    return result
